"""CPU posthoc tendencies of already-frozen own-layer K24 features on all96 OFF inputs.

Genuine retained signed TopK50 is recomputed with the unchanged canonical encoder.
No selected-column projection substitute, model generation, downloads or refitting.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch  # noqa: E402

from experiments.jobs import greedy_structural_numeric_screen as structural  # noqa: E402
from experiments.jobs.sae_strength_precision_curve import typed_equal  # noqa: E402
from mindscopex_analysis import feature_tendency_reporting as stats  # noqa: E402
from mindscopex_analysis import targeted_type_feature_scanner as core  # noqa: E402
from scripts import plan_targeted_feature_followups_20261007 as planner  # noqa: E402
from scripts import prepare_targeted_type_bank_causal_20261007 as source  # noqa: E402
from scripts import report_targeted_type_bank_causal_20261007 as presentation  # noqa: E402
from scripts import scan_targeted_type_features_multilayer_20261007 as own  # noqa: E402
from scripts.append_greedy_cat_norm_diagnostic_20261006 import save_fixed  # noqa: E402

NAME = "posthoc_frozen_own_layer_K24_retained_TopK50_full96_v1"
BUNDLE = "results/analysis/targeted_20261007/structural27b_L47L55L63_full_0057"
RAW = "results/analysis/targeted_20261007/selected_K24_tendencies_full96_v1"
OUT = "results/analysis/presentation/2026-10-07/feature_tendencies"
LAYERS = (47, 55, 63)
LIMIT = (
    "Posthoc descriptive tendency/contexts of already selected DISC K24 IDs, not new selection. "
    "Features were chosen from one transport family; all96 includes DISC, internal heldout and CF. "
    "Positive retained activation does not establish intuition, semantics or causal influence. "
    "Only these24 selected IDs per layer are reported: a selection-biased descriptive view. "
    "No normal arithmetic control is present in structural96; clean wording is not that benchmark. "
    "Wrong OTHER and designated foil remain distinct. No feature/alpha/layer is reselected using "
    "heldout/CF/outcomes; no J-guided experiment decision uses these posthoc context ranks."
    " Coefficient magnitudes use separate SAE scales: not directly comparable across layers."
)


def encoded(value):
    return presentation.encoded(value)


def load_json(path):
    return json.loads(Path(path).read_bytes())


def checked_output(path, *, prefix, root=ROOT):
    root = Path(root).resolve()
    path = Path(path)
    target = (path if path.is_absolute() else root / path).resolve()
    if not target.is_relative_to(root / prefix):
        raise ValueError("Dedicated_tendency_output_required")
    return target


def audit_source_bundle(bundle_dir, *, root=ROOT, plan=None, state=None):
    root = Path(root).resolve()
    report, tensors, scanner_receipt = source.read_scanner_bundle(bundle_dir, root=root)
    if report is None or tensors is None:
        raise ValueError("Completed_frozen_multilayer_candidate_bundle_required")
    bundles = {b["layer_zero_based"]: b for b in report["bundles"]}
    if set(bundles) != set(LAYERS) or len(report["bundles"]) != 3:
        raise ValueError("Exactly_one_frozen_bundle_per_requested_layer_required")
    first = bundles[47]
    if any(
        not typed_equal(b["source_runs"], first["source_runs"])
        or b["dataset_sha256"] != first["dataset_sha256"]
        or b["asset_path"] != first["asset_path"]
        or not typed_equal(b["model_regime"], first["model_regime"])
        or b.get("all_cohort_cases_FULL_verified") is not True
        or len(b["fit_case_ids"]) != 2
        for b in bundles.values()
    ):
        raise ValueError("Same_complete_cohort_regime_two_fit_inputs_required")
    asset_raw = (root / first["asset_path"]).read_bytes()
    if planner.digest(asset_raw) != first["dataset_sha256"]:
        raise ValueError("Frozen_full96_dataset_SHA_changed")
    asset = json.loads(asset_raw)
    case_lookup = {
        c["case_id"]: {**c, "prompt": c.get("prompt", c["question"] + structural.RUNTIME_SUFFIX)}
        for c in asset["cases"]
    }
    if len(case_lookup) != 96 or len(asset["cases"]) != 96:
        raise ValueError("Exact96_unique_preregistered_inputs_required")
    cases, rows, h0s = {}, {}, {layer: {} for layer in LAYERS}
    evidence = []
    for expected in first["source_runs"]:
        actual, contents = planner.collect_source(
            expected["run_directory"], root=root, plan=plan, state=state
        )
        if contents is None or not typed_equal(actual, expected):
            raise ValueError("Actual_source_FULL_receipt_and_frozen_scanner_proof_required")
        run = planner.repository_run(expected["run_directory"], root)
        cache_path = run / "artifacts" / expected["cache"]["file"]
        if core.file_sha(cache_path) != expected["cache"]["file_sha256"]:
            raise ValueError("Actual_complete_source_cache_SHA_required")
        cache = torch.load(cache_path, map_location="cpu", weights_only=True)
        generic = expected["job"] == planner.TARGETED_JOB
        off_rows = [r for r in contents["rows"] if r["enable_thinking"] is False]
        off = {r["case_id"]: r for r in off_rows}
        if len(off) != len(off_rows) or set(off) != {c["case_id"] for c in contents["cases"]}:
            raise ValueError("Exactly_one_actual_OFF_per_FULL_source_input_required")
        for case in contents["cases"]:
            cid = case["case_id"]
            if cid in cases or cid not in case_lookup or not typed_equal(case, case_lookup[cid]):
                raise ValueError("Source_input_duplicate_or_changed_metadata")
            cases[cid], rows[cid] = case, off[cid]
            vectors = cache[cid + "::OFF"]["residuals"] if generic else cache[cid]
            for layer in LAYERS:
                h0 = vectors[layer]
                expected_hash = expected["cache"]["cases"][cid]["shape_dtype_and_h0_sha256"][
                    str(layer)
                ]
                if (
                    h0.device.type != "cpu"
                    or h0.dtype != torch.bfloat16
                    or h0.shape != (5120,)
                    or not bool(torch.isfinite(h0).all())
                    or core.tensor_sha(h0) != expected_hash
                ):
                    raise ValueError("Actual_ALL96_own_layer_native_h0_SHA_required")
                h0s[layer][cid] = h0.clone().contiguous()
        evidence.append(actual)
        del cache
    if set(cases) != set(case_lookup):
        raise ValueError("Every96_input_must_be_FULL_collected_no_partial_statistics")
    for layer, bundle in bundles.items():
        saved = tensors[bundle["tensor_bundle_key"]]
        if (
            saved["layer_zero_based"] != layer
            or not typed_equal(bundle["encoder_protocol"], own.encoder_protocol(layer, root=root))
            or set(saved["h0_by_case"]) != set(bundle["fit_case_ids"])
        ):
            raise ValueError("Frozen_own_layer_fit_coordinates_required")
        for cid in bundle["fit_case_ids"]:
            if cases[cid]["split"] != "discovery" or not torch.equal(
                h0s[layer][cid], saved["h0_by_case"][cid]
            ):
                raise ValueError("Original_DISC_fit_h0_identity_required")
        bank = selected_bank(bundle)
        ids = saved["feature_ids"].tolist()
        columns = saved["decoder_vectors"][:, [ids.index(fid) for fid in bank["feature_ids"]]]
        if core.tensor_sha(columns.contiguous()) != bank["decoder_columns_sha256"]:
            raise ValueError("Already_selected_K24_decoder_SHA_required")
    return bundles, tensors, scanner_receipt, cases, rows, h0s, evidence


def selected_bank(bundle):
    banks = [b for b in bundle["selection"]["banks"] if 24 in b["requested_widths"]]
    if len(banks) != 1:
        raise ValueError("Exactly_one_already_selected_K24_bank_per_layer_required")
    bank = banks[0]
    if (
        bank["actual_width"] != 24
        or len(bank["feature_ids"]) != 24
        or len(set(bank["feature_ids"])) != 24
        or bank["scope"] != "family_exploratory_candidate"
        or bank["all_eligible_families"] != 1
        or bank["gate"] != "B_OTHER"
        or bank.get("layer_zero_based") != bundle["layer_zero_based"]
        or bank.get("feature_IDs_copied_from_other_layer") is not False
    ):
        raise ValueError("Frozen_24_own_layer_one_family_OTHER_bank_required")
    return bank


def input_metadata(case, row, *, fit_ids, layer, bank):
    return {
        "layer_zero_based": layer,
        "bank_id": bank["bank_id"],
        "case_id": case["case_id"],
        "primary_type": case["primary_type"],
        "condition": case["condition"],
        "split": case["split"],
        "pair_id": case["pair_id"],
        "semantic_group": case["semantic_group"],
        "correct_answer": case["correct_answer"],
        "designated_foil": case["lure_answer"],
        "source_OFF_answer": row["answer"],
        "source_OFF_answer_label": row["answer_label"],
        "source_OFF_raw_text": row["raw_text"],
        "source_OFF_generated_token_ids": row["generated_token_ids"],
        "input_tokens": row.get("input_tokens"),
        "prompt": case["prompt"],
        "question": case.get("question", case["prompt"]),
        "facts": case.get("facts"),
        "source_parameter": case.get("source_parameter"),
        "selection_fit_input": case["case_id"] in fit_ids,
        "evaluation_role": "posthoc_descriptive_frozen_feature_tendencies",
        "feature_selection_allowed": False,
        "independent_final_test": False,
    }


def describe_layer(bundle, encodings, cases, off_rows):
    layer, bank = bundle["layer_zero_based"], selected_bank(bundle)
    feature_rows, case_rows = [], []
    fit_ids = set(bundle["fit_case_ids"])
    for cid in sorted(cases):
        record = encodings[cid]
        metadata = input_metadata(
            cases[cid], off_rows[cid], fit_ids=fit_ids, layer=layer, bank=bank
        )
        selected = stats.retained_selected(record, bank["feature_ids"])
        feature_rows.extend(
            {**metadata, **entry, "h0_sha256": record["h0_sha256"]} for entry in selected
        )
        case_rows.append(
            {
                **metadata,
                "h0_sha256": record["h0_sha256"],
                "signed_TopK50_indices_sha256": record["indices_sha256"],
                "signed_TopK50_values_sha256": record["values_sha256"],
                "selected_retained_count": sum(r["retained"] for r in selected),
                "selected_positive_retained_count": sum(r["positive_retained"] for r in selected),
                "selected_negative_retained_count": sum(r["negative_retained"] for r in selected),
                "selected_zero_retained_count": sum(r["zero_retained"] for r in selected),
                "selected_positive_coefficient_sum": math.fsum(
                    r["sparse_coefficient"] for r in selected if r["positive_retained"]
                ),
            }
        )
    feature_summary, bank_summary = stats.summarize_selected(
        feature_rows, case_rows, layer=layer, bank=bank
    )
    return {
        "layer_zero_based": layer,
        "bundle_id": bundle["bundle_id"],
        "fixed_bank": bank,
        "signed_topk50_encodings": encodings,
        "feature_case_rows": feature_rows,
        "case_bank_rows": case_rows,
        "feature_strata": feature_summary,
        "bank_strata": bank_summary,
        "type_selectivity_descriptive": stats.selectivity(
            feature_rows,
            fitted_type=bank["primary_type"],
            feature_ids=bank["feature_ids"],
            layer=layer,
            bank_id=bank["bank_id"],
        ),
        "top_context_examples": stats.contexts(feature_rows),
        "feature_semantics_validated": False,
        "causal_effect_established_by_this_analysis": False,
        "raw_coefficient_magnitudes_cross_layer_comparable": False,
        "normal_arithmetic_inputs": sum(
            c["primary_type"] == "numeric_control" for c in cases.values()
        ),
        "interpretation_limit": LIMIT,
    }


def analyze(
    bundle_dir,
    checkpoint_paths,
    *,
    root=ROOT,
    plan=None,
    state=None,
    threads=4,
    fit_only=False,
    raw_dir=None,
):
    if type(threads) is not int or not 1 <= threads <= 8:
        raise ValueError("Conservative_CPU_thread_count_1_to8_required")
    if set(checkpoint_paths) != set(LAYERS):
        raise ValueError("Three_explicit_existing_own_layer_checkpoints_required")
    torch.set_num_threads(threads)
    started = time.perf_counter()
    bundles, tensors, receipt, cases, rows, h0s, sources = audit_source_bundle(
        bundle_dir, root=root, plan=plan, state=state
    )
    manifest = own.load_manifest(root)
    results, timing = [], []
    for layer in LAYERS:
        load_start = time.perf_counter()
        sae, sae_receipt = own.load_local_layer_sae(checkpoint_paths[layer], layer, manifest)
        if not typed_equal(sae_receipt, bundles[layer]["sae_checkpoint_receipt"]):
            raise ValueError("Actual_original_own_layer_SAE_receipt_changed")
        selected_bank(bundles[layer])
        saved = tensors[bundles[layer]["tensor_bundle_key"]]
        union = saved["feature_ids"].tolist()
        if not torch.equal(saved["decoder_vectors"], sae.W_dec[:, union].contiguous()):
            raise ValueError("Actual_original_frozen_decoder_columns_changed")
        load_seconds = time.perf_counter() - load_start
        encodings, fit_seconds = {}, []
        for cid in bundles[layer]["fit_case_ids"]:
            encode_start = time.perf_counter()
            record = own.canonical_layer_encode(h0s[layer][cid], sae)
            fit_seconds.append(time.perf_counter() - encode_start)
            if not typed_equal(record, bundles[layer]["signed_topk50_encodings"][cid]):
                raise ValueError("Original_fit_signed_TopK50_encoding_bit_exact_gate_failed")
            encodings[cid] = record
        measured = {
            "layer_zero_based": layer,
            "checkpoint_load_verify_seconds": load_seconds,
            "original_fit_encodings_bit_exact": True,
            "n_fit_timed": 2,
            "fit_encode_seconds": fit_seconds,
            "fit_mean_seconds": stats.mean(fit_seconds),
            "estimated_96_encoding_seconds_from_2": stats.mean(fit_seconds) * 96,
            "CPU_threads": threads,
            "own_row_batch_shape": [5120],
            "feature_block_shape": [512, 5120],
            "signed_TopK": 50,
        }
        print(json.dumps({"progress": "fit2_verified_timing", **measured}), flush=True)
        if not fit_only:
            rest_start = time.perf_counter()
            for position, cid in enumerate(sorted(cases), 1):
                if cid not in encodings:
                    encodings[cid] = own.canonical_layer_encode(h0s[layer][cid], sae)
                if position % 16 == 0:
                    print(
                        json.dumps(
                            {
                                "progress": "canonical_all96",
                                "layer": layer,
                                "completed": position,
                                "total": 96,
                            }
                        ),
                        flush=True,
                    )
            measured["additional94_encode_seconds"] = time.perf_counter() - rest_start
            described = describe_layer(bundles[layer], encodings, cases, rows)
            described.update(
                sae_checkpoint_receipt=sae_receipt,
                encoding_timing=measured,
                source_scanner_provenance=receipt,
            )
            results.append(described)
            if raw_dir is not None:
                save_fixed(Path(raw_dir) / f"layer{layer}.json", encoded(described))
        timing.append(measured)
        del sae
        gc.collect()
    return {
        "analysis": NAME,
        "status": "fit_only_timing" if fit_only else "complete_ALL96_3layers",
        "n_unique_inputs": 96,
        "n_layers": 3,
        "n_original_selected_feature_IDs_per_layer": 24,
        "n_selected_layer_feature_coordinates": 72,
        "same_integer_ID_across_layers_is_not_same_feature": True,
        "source_scanner_provenance": receipt,
        "source_runs": sources,
        "timing": timing,
        "elapsed_seconds": time.perf_counter() - started,
        "runtime": {
            "torch_version": str(torch.__version__),
            "CPU_threads": torch.get_num_threads(),
            "interop_threads": torch.get_num_interop_threads(),
            "CUDA_matmul_TF32": torch.backends.cuda.matmul.allow_tf32,
            "model_generation_calls": 0,
            "downloads": 0,
            "queue_writes": 0,
            "SAE_checkpoints_loaded_sequentially": True,
        },
        "layers": results,
        "feature_selection_allowed": False,
        "heldout_CF_or_outcomes_used_to_reselect": False,
        "interpretation_limit": LIMIT,
    }


def write_outputs(report, raw_dir, output, *, root=ROOT):
    if report["status"] != "complete_ALL96_3layers" or len(report["layers"]) != 3:
        raise ValueError("Only_complete_all96_all3layers_may_be_exported")
    raw = checked_output(raw_dir, prefix="results/analysis/targeted_20261007", root=root)
    destination = checked_output(output, prefix=OUT, root=root)
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("Existing_tendency_output_is_immutable_and_must_be_preserved")
    source_paths = (
        "scripts/analyze_targeted_feature_tendencies_20261007.py",
        "src/mindscopex_analysis/feature_tendency_reporting.py",
        own.CORE_PATH,
        "scripts/scan_targeted_type_features_multilayer_20261007.py",
        "scripts/plan_targeted_feature_followups_20261007.py",
        source.SCRIPT_PATH,
        "scripts/append_greedy_structural_numeric_screen_27b_20261006.py",
        "scripts/verify_targeted_27b_sae_layer_manifest_20261007.py",
        "experiments/jobs/greedy_structural_numeric_screen.py",
        "scripts/report_targeted_type_bank_causal_20261007.py",
    )
    proof = {
        "analysis": NAME,
        "source_code_sha256": {path: core.file_sha(Path(root) / path) for path in source_paths},
        "original_scanner_and_banks_modified": False,
        "files": {
            f"layer{layer['layer_zero_based']}.json": {
                "sha256": core.file_sha(raw / f"layer{layer['layer_zero_based']}.json"),
                "size_bytes": (raw / f"layer{layer['layer_zero_based']}.json").stat().st_size,
            }
            for layer in report["layers"]
        },
    }
    summary = {k: v for k, v in report.items() if k != "layers"}
    save_fixed(raw / "summary.json", encoded(summary))
    proof["files"]["summary.json"] = {
        "sha256": core.file_sha(raw / "summary.json"),
        "size_bytes": (raw / "summary.json").stat().st_size,
    }
    save_fixed(raw / "analysis_manifest.json", encoded(proof))
    exports = {
        name: [row for layer in report["layers"] for row in layer[name]]
        for name in (
            "case_bank_rows",
            "feature_case_rows",
            "feature_strata",
            "bank_strata",
            "type_selectivity_descriptive",
            "top_context_examples",
        )
    }
    metrics = {
        **summary,
        "raw_analysis_manifest": proof,
        "raw_directory": raw.relative_to(Path(root).resolve()).as_posix(),
        **exports,
    }
    destination.mkdir(parents=True, exist_ok=True)
    save_fixed(destination / "metrics.json", encoded(metrics))
    for name, rows in exports.items():
        save_fixed(destination / (name + ".csv"), presentation.csv_bytes(rows))
    save_fixed(destination / "report.html", tendency_html(metrics).encode("utf8"))
    return {
        "raw_directory": raw.relative_to(Path(root).resolve()).as_posix(),
        "presentation_directory": destination.relative_to(Path(root).resolve()).as_posix(),
    }


def tendency_html(report):
    import html

    parts = [
        "<!doctype html><html lang='ko'><meta charset='utf-8'><title>고정 특징24개 경향</title>",
        "<style>body{font:16px/1.5 system-ui;margin:32px auto;max-width:1100px;padding:20px}"
        "table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #ddd;"
        "padding:8px;text-align:left}.example{background:#f4f6f8;padding:12px;margin:10px 0}"
        ".note{font-size:14px;color:#555}</style>",
        "<h1>이미 고른 특징24개 · 어디에서 활성화될까?</h1>",
        "<p>27B · 추론 OFF · 입력96개 · 층47/55/63 각자 다른 SAE/특징24개</p>",
        "<p>유형4개 각24입력 · 함정24/대조24/전제변경48 · "
        "선정용32/내부 held16/안전성48 · 별도 일반 산술0개</p>",
        "<p class='note'>한 교통 문제 계열에서 고른 후보. 새 의미 이름을 붙이거나 "
        "함정의 원인으로 단정할 수 없음. 대조 문항은 일반 산술 벤치마크가 아님.</p>",
    ]
    type_names = {
        "relation": "수치 관계 놓침",
        "premise": "결정적 전제 놓침",
        "role": "질문 대상 혼동",
        "familiar": "익숙한 답 재사용",
    }
    for layer in LAYERS:
        parts.append(f"<h2>{layer}층 · 유형별 활성 특징 수</h2>")
        parts.append(
            "<table><tr><th>유형</th><th>입력</th><th>평균 활성 특징 / 24</th>"
            "<th>선정 특징이 하나라도 활성인 입력</th></tr>"
        )
        rows = [
            r
            for r in report["bank_strata"]
            if r["layer_zero_based"] == layer and r["axis"] == "primary_type"
        ]
        for row in rows:
            parts.append(
                f"<tr><td>{html.escape(type_names.get(row['stratum'], row['stratum']))}</td>"
                f"<td>{row['n_unique_inputs']}</td>"
                f"<td>{row['mean_selected_positive_retained_count']:.2f}</td>"
                f"<td>{row['inputs_with_any_selected_positive']}</td></tr>"
            )
        parts.append(
            "</table><p class='note'>실제 signed TopK50 안에 남은 양수만 활성로 계산. "
            "TopK 밖 특징의 Wenc 투영값을 활성로 대체하지 않음.</p>"
        )
        contexts = [
            r
            for r in report["top_context_examples"]
            if r["layer_zero_based"] == layer
            and r["context_scope"] == "outside_original_selection_pair"
            and r["context_rank"] == 1
        ]
        parts.append(
            "<details><summary>선정에 쓰지 않은 입력의 활성 예시 (같은 계열·CF 포함)</summary>"
        )
        for row in contexts:
            parts.append(
                "<div class='example'>"
                f"특징 {row['feature_id']} · 활성 {row['sparse_coefficient']:.3f} · "
                f"{html.escape(row['primary_type'])}/{html.escape(row['condition'])} · "
                f"{html.escape(row['split'])}<br>"
                + html.escape(row["prompt"])
                + f"<p>정답 {html.escape(row['correct_answer'])} · 실제 OFF답 "
                f"{html.escape(row['source_OFF_answer'])} "
                f"({html.escape(row['source_OFF_answer_label'])})</p></div>"
            )
        parts.append("</details>")
    parts.append("<p class='note'>" + html.escape(LIMIT) + "</p></html>")
    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, default=ROOT / BUNDLE)
    parser.add_argument("--checkpoint47", type=Path, required=True)
    parser.add_argument("--checkpoint55", type=Path, required=True)
    parser.add_argument("--checkpoint63", type=Path, required=True)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--fit-only", action="store_true")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / RAW)
    parser.add_argument("--output", type=Path, default=ROOT / OUT)
    args = parser.parse_args()
    if args.fit_only and args.write:
        raise ValueError("Fit_timing_cannot_publish_full96_results")
    raw = (
        checked_output(args.raw_dir, prefix="results/analysis/targeted_20261007")
        if args.write
        else None
    )
    result = analyze(
        args.bundle_dir,
        {47: args.checkpoint47, 55: args.checkpoint55, 63: args.checkpoint63},
        plan=load_json(args.queue),
        state=load_json(args.state),
        threads=args.threads,
        fit_only=args.fit_only,
        raw_dir=raw,
    )
    outputs = write_outputs(result, args.raw_dir, args.output) if args.write else {}
    print(
        json.dumps(
            {
                **{
                    k: result[k]
                    for k in (
                        "analysis",
                        "status",
                        "n_unique_inputs",
                        "n_layers",
                        "n_selected_layer_feature_coordinates",
                        "timing",
                        "elapsed_seconds",
                        "runtime",
                    )
                },
                "frozen_scanner_manifest_sha256": result["source_scanner_provenance"][
                    "manifest_sha256"
                ],
                **outputs,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
