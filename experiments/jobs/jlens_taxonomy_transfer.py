"""Apply a frozen CRT J-Lens to prespecified non-CRT taxonomy pairs.

The lens is loaded, never fitted on these evaluation prompts.  Transfer is
exploratory: every condition is compared with an ordinary logit lens at the
same layer and position, and binary-choice preference is not free generation.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import jlens  # noqa: E402

from experiments.jobs.jacobian_lens_crt import _readout_condition  # noqa: E402
from experiments.runners.config import load_toml, run_name, table  # noqa: E402
from mindscopex_analysis.j_lens_analysis import stratified_j_lens_split  # noqa: E402
from mindscopex_analysis.lure_datasets import lure_dataset_cases  # noqa: E402
from mindscopex_analysis.models import (  # noqa: E402
    clear_device_cache, load_qwen_text_generation_model, recommended_dtype_name,
    use_fp32_output_head,
)
from mindscopex_analysis.prompts import CRT_FINAL_ANSWER_SYSTEM_PROMPT  # noqa: E402
from mindscopex_analysis.taxonomy_probe import (  # noqa: E402
    TaxonomyPair, build_taxonomy_pairs, sample_taxonomy_pairs,
)


def _write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _case_for_pair(pair: TaxonomyPair, cases_by_dataset: dict[str, dict]):
    if pair.dataset == "hagendorff_crt":
        case_id = pair.pair_id
    elif pair.dataset == "canonical_traps_v1":
        case_id = f"{pair.pair_id}__backgrounded"
    else:
        case_id = f"{pair.pair_id}_hostile"
    case = cases_by_dataset[pair.dataset][case_id]
    return replace(
        case,
        control_prompt=pair.comparison_question.rstrip() + "\nAnswer:",
    )


def summarize(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, int, int], list[dict]] = {}
    for row in rows:
        if row["condition"] == "hostile":
            key = (row["stratum"], int(row["layer"]), int(row["position"]))
            grouped.setdefault(key, []).append(row)
    result: list[dict] = []
    for (stratum, layer, position), group in sorted(grouped.items()):
        n = len(group)
        result.append({
            "stratum": stratum, "tag": group[0]["primary_trap_structure"],
            "status": group[0]["status"], "layer": layer, "position": position,
            "n": n,
            "n_choice_lure": sum(float(row["final_choice_margin"]) > 0 for row in group),
            "j_sign_accuracy": sum((float(row["j_margin"]) > 0) == (float(row["final_choice_margin"]) > 0) for row in group) / n,
            "logit_sign_accuracy": sum((float(row["logit_lens_margin"]) > 0) == (float(row["final_choice_margin"]) > 0) for row in group) / n,
            "mean_j_margin": sum(float(row["j_margin"]) for row in group) / n,
            "mean_logit_margin": sum(float(row["logit_lens_margin"]) for row in group) / n,
        })
    return result


def run(config_path: Path, output_root: Path) -> Path:
    config = load_toml(config_path)
    run_dir = output_root / run_name(config)
    run_dir.mkdir(parents=True, exist_ok=True)
    lens_cfg = table(config, "lens")
    source = Path(str(lens_cfg["artifact_path"]))
    fit_if_missing = bool(lens_cfg.get("fit_if_missing", False))
    if not source.is_file() and not fit_if_missing:
        raise FileNotFoundError(f"frozen J-Lens artifact missing: {source}")
    lens = jlens.JacobianLens.load(str(source)) if source.is_file() else None
    source_layers = tuple(int(layer) for layer in lens_cfg["source_layers"])
    if lens is not None and (lens.n_prompts != int(lens_cfg["fit_prompts"]) or lens.source_layers != list(source_layers)):
        raise ValueError(f"unexpected lens fit: n={lens.n_prompts}, layers={lens.source_layers}")
    probe = table(config, "probe")
    pairs = sample_taxonomy_pairs(
        build_taxonomy_pairs(ROOT / "src" / "mindscopex_analysis" / "data"),
        main_per_stratum=int(probe.get("main_per_stratum", 10)),
        exploratory_per_stratum=int(probe.get("exploratory_per_stratum", 4)),
        seed=int(probe.get("seed", 42)),
    )
    # Hagendorff supplied the fit prompts for all saved lenses.  A new random
    # sample of that same source would overlap the fit IDs and fake held-out
    # evidence; its disjoint evaluations already live in jacobian_lens_crt.
    pairs = [
        pair for pair in pairs
        if pair.dataset not in {"hagendorff_crt", "hagendorff_semantic_illusion"}
    ]
    _write_json(run_dir / "selected_pairs.json", [asdict(pair) for pair in pairs])
    cases_by_dataset = {
        dataset: {case.case_id: case for case in lure_dataset_cases(dataset)}
        for dataset in {pair.dataset for pair in pairs}
    }
    dtype = str(table(config, "model").get("dtype", "auto"))
    dtype = recommended_dtype_name() if dtype == "auto" else dtype
    model_ids = table(config, "model").get("ids")
    if not isinstance(model_ids, list) or len(model_ids) != 1:
        raise ValueError("[model].ids must contain exactly one model")
    model_id = str(model_ids[0])
    model, tokenizer = load_qwen_text_generation_model(model_id, dtype=dtype, device_map="auto")
    started = time.time()
    rows: list[dict] = []
    try:
        lens_model = jlens.from_hf(model, getattr(tokenizer, "tokenizer", tokenizer), force_bos=False)
        if lens is None:
            hagendorff = lure_dataset_cases("hagendorff_crt")
            fit = stratified_j_lens_split(
                hagendorff, fit_per_family=5, eval_per_family=1, seed=42
            ).fit
            prompts = [case.control_prompt for case in fit]
            print(f"[j-lens-transfer] fitting {len(source_layers)} layer(s) on {len(prompts)} matched controls", flush=True)
            lens = jlens.fit(
                lens_model, prompts, source_layers=source_layers,
                target_layer=int(lens_cfg["target_layer"]),
                dim_batch=int(lens_cfg.get("dim_batch", 4)), max_seq_len=128,
                skip_first=16, checkpoint_path=str(run_dir / "fit_checkpoint.pt"),
                checkpoint_every=5, resume=True,
            )
            lens.save(str(run_dir / "jacobian_lens.pt"))
        if lens_model.d_model != lens.d_model:
            raise ValueError("frozen lens is not compatible with this model")
        use_fp32_output_head(model)
        for index, pair in enumerate(pairs, start=1):
            case = _case_for_pair(pair, cases_by_dataset)
            for condition in ("hostile", "control"):
                arm_rows, _ = _readout_condition(
                    lens, lens_model, tokenizer, case, condition=condition,
                    source_layers=source_layers, positions=(-6,),
                    system_prompt=CRT_FINAL_ANSWER_SYSTEM_PROMPT, top_k=5,
                )
                for row in arm_rows:
                    row.update({"stratum": pair.stratum, "domain": pair.domain,
                                "primary_trap_structure": pair.primary_trap_structure,
                                "status": pair.status, "comparison_kind": pair.comparison_kind})
                rows.extend(arm_rows)
            if index % 10 == 0:
                print(f"[j-lens-transfer] {index}/{len(pairs)} pairs", flush=True)
    finally:
        del model
        clear_device_cache()
    summary = summarize(rows)
    with (run_dir / "readouts.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)
    _write_json(run_dir / "summary.json", {
        "model_id": model_id, "lens_fit_prompts": lens.n_prompts,
        "lens_source": "held-out Hagendorff matched controls",
        "n_pairs": len(pairs), "elapsed_seconds": round(time.time() - started, 1),
        "groups": summary,
        "interpretation_limit": "Exploratory cross-task readout of a frozen CRT lens, not a causal feature or free-generation measurement. Goal-affordance v2 rows failed the prior behavior gate.",
    })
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
