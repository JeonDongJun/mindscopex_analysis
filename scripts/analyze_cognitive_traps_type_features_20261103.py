"""Discover per-type SAE candidates blindly, then evaluate two held-out world splits."""

from __future__ import annotations

import csv
import hashlib
import html
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import cognitive_traps_type_feature_statistics_20261103 as stats  # noqa: E402

RESULT = ROOT / "results/cognitive_traps_type_features_20261103"
MODELS = ("2b", "9b", "27b", "35ba3b")
LABELS = {
    "sum_difference": "합·차 계산",
    "denominator_switch": "분모 전환",
    "irrelevant_number": "무관 수치",
    "work_rate": "공동 작업률",
    "conditional_direction": "조건 방향",
    "belief_bias": "범주 포함 관계",
    "false_premise": "잘못된 전제",
    "quantifier_scope": "양화사 범위",
    "reported_claim": "보고된 주장·출처",
    "base_rate": "기저율·조건부 확률",
    "state_tracking": "상태 추적",
    "sequential_percentage": "순차 비율 변화",
}


def sha(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def csv_write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def checkpoint_paths(entry):
    names = entry["artifacts"]
    return {
        kind: RESULT / next(name for name in names if name.endswith("/" + kind))
        for kind in ("anchors.npz", "panel.npz", "receipt.json")
    }


def extract_token_examples(feature, panel, token_data, maximum=6):
    import numpy as np

    flattened = []
    for case in token_data["cases"]:
        if case["panel_offset"] != len(flattened):
            raise ValueError("Panel token offsets differ from encoded residual sequence")
        flattened.extend((case, token) for token in case["tokens"])
    if len(flattened) != len(panel["indices"]):
        raise ValueError("Panel token coverage differs")
    positions, slots = np.where(panel["indices"] == feature["feature_id"])
    values = panel["values"][positions, slots]
    order = np.argsort(-values, kind="stable")
    target, other, all_regions = [], [], Counter()
    seen = set()
    for index in order:
        position = int(positions[index])
        case, token = flattened[position]
        all_regions[token["region"]] += 1
        if token["region"] not in {"facts", "query"}:
            continue
        group = target if case["family"] == feature["family"] else other
        identity = case["case_id"], token["position"]
        if len(group) >= maximum or identity in seen:
            continue
        seen.add(identity)
        tokens = case["tokens"]
        local = token["position"]
        context = "".join(
            t["text"]
            for t in tokens[max(0, local - 7) : local + 8]
            if t["region"] in {"facts", "query"}
        )
        group.append(
            {
                "case_id": case["case_id"],
                "family": case["family"],
                "condition": case["condition"],
                "token_position": local,
                "token_id": token["id"],
                "token_text": token["text"],
                "region": token["region"],
                "activation": float(values[index]),
                "context": context,
            }
        )
    return {
        "target_type_tokens": target,
        "other_type_tokens": other,
        "active_token_regions_in_fixed96_discovery_inputs": dict(all_regions),
    }


def main():
    import numpy as np

    plan = json.loads((RESULT / "phase2_frozen_plan.json").read_text())
    if sha(Path(stats.__file__)) != plan["statistics_source_sha256"]:
        raise ValueError("Pre-encoding statistics recipe changed")
    recipe = plan["analysis_recipe"]
    manifest_path = RESULT / "sae_completed.json"
    manifest = json.loads(manifest_path.read_text())
    entries = manifest["checkpoints"]
    if len(entries) != 320 or len({r["checkpoint_id"] for r in entries}) != 320:
        raise ValueError("All320 actual official SAE results required")
    output = RESULT / "report"
    output.mkdir(exist_ok=True)
    metadata = {
        key: json.loads((RESULT / "runs" / key / "capture_metadata.json").read_text())
        for key in MODELS
    }
    designs = {key: stats.build_design(value) for key, value in metadata.items()}
    candidates = []
    fits = []
    entry_map = {}
    # First pass uses discovery cases only for feature/layer ranking.
    for entry in entries:
        paths = checkpoint_paths(entry)
        for name in ("anchors.npz", "receipt.json"):
            relative = paths[name].relative_to(RESULT).as_posix()
            if sha(paths[name]) != entry["artifacts"][relative]["sha256"]:
                raise ValueError("Sparse artifact bytes changed")
        receipt = json.loads(paths["receipt.json"].read_text())
        key = receipt["model_key"]
        with np.load(paths["anchors.npz"]) as archive:
            hits = stats.world_hits(
                archive["indices"],
                archive["values"],
                designs[key],
                receipt["d_sae"],
                minimum_conditions=recipe["world_active_min_conditions"],
            )
        rows = stats.discovery_candidates(
            hits, designs[key], receipt, recipe["per_layer_candidates_per_type"]
        )
        for row in rows:
            row.update(
                sae_training_target_repo=receipt["sae_training_target_repo"],
                target_repo_matches=receipt["target_repo_matches"],
                discovery_prompt_end_centered_FVU=receipt["discovery_prompt_end_centered_FVU"],
                discovery_prompt_end_mean_cosine=receipt["discovery_prompt_end_mean_cosine"],
            )
        candidates.extend(rows)
        fits.append({k: v for k, v in receipt.items() if k not in {"encoder", "tie_rule"}})
        entry_map[entry["checkpoint_id"]] = entry
    dump(output / "discovery_layer_candidates.json", {"candidates": candidates})
    selected = stats.select_across_layers(
        candidates, recipe["selected_per_model_variant_type"], recipe["max_selected_per_layer"]
    )
    for index, row in enumerate(selected):
        row["selection_index"] = index
        row["feature_namespace"] = (
            f"{row['repo_id']}@{row['revision']}/layer{row['layer']}/feature{row['feature_id']}"
        )
    freeze = {
        "status": "frozen_before_heldout_prevalence_evaluation",
        "selected": selected,
        "selection_uses": "Discovery only; no correctness, answer text, validation/test effect.",
        "statistics_source_sha256": plan["statistics_source_sha256"],
        "analysis_source_sha256": sha(Path(__file__)),
        "sparse_manifest_sha256": sha(manifest_path),
    }
    freeze_path = output / "feature_selection_frozen.json"
    if freeze_path.exists():
        if json.loads(freeze_path.read_text()) != freeze:
            raise ValueError("Frozen feature selection differs; no post-hoc replacement")
    else:
        with freeze_path.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(freeze, ensure_ascii=False, indent=2) + "\n")
    # The selected identities are now immutable. Only now evaluate held-out worlds.
    by_checkpoint = defaultdict(list)
    for row in selected:
        by_checkpoint[row["checkpoint_id"]].append(row)
    evaluated = []
    for checkpoint, features in by_checkpoint.items():
        paths = checkpoint_paths(entry_map[checkpoint])
        receipt = json.loads(paths["receipt.json"].read_text())
        key = receipt["model_key"]
        with np.load(paths["anchors.npz"]) as archive:
            primary = stats.world_hits(
                archive["indices"], archive["values"], designs[key], receipt["d_sae"]
            )
            site_hits = [primary] + [
                stats.world_hits(
                    archive["indices"], archive["values"], designs[key], receipt["d_sae"], anchor=i
                )
                for i in (1, 2)
            ]
        with np.load(paths["panel.npz"]) as archive:
            panel = {name: archive[name] for name in ("indices", "values")}
        token_data = json.loads((RESULT / "runs" / key / "panel_tokens.json").read_text())
        for feature in features:
            active = primary[:, feature["feature_id"]]
            validation = stats.split_metrics(
                active, designs[key], feature["family"], stats.SPLITS[1]
            )
            test = stats.split_metrics(active, designs[key], feature["family"], stats.SPLITS[2])
            sites = []
            for name, current in zip(metadata[key]["anchor_names"], site_hits, strict=True):
                target = [i for i, w in enumerate(designs[key]) if w["family"] == feature["family"]]
                background = [
                    i for i, w in enumerate(designs[key]) if w["family"] != feature["family"]
                ]
                values = current[:, feature["feature_id"]]
                sites.append(
                    {
                        "anchor": name,
                        "target_world_hits": int(values[target].sum()),
                        "target_world_n": 30,
                        "other_world_hits": int(values[background].sum()),
                        "other_world_n": 330,
                    }
                )
            evaluated.append(
                feature
                | {
                    "validation": validation,
                    "reserved_test": test,
                    "site_diagnostics": sites,
                    "token_examples": extract_token_examples(feature, panel, token_data),
                }
            )
    evaluated.sort(key=lambda r: r["selection_index"])
    adjusted = stats.holm_adjust([r["reserved_test"]["p_one_sided"] for r in evaluated])
    for row, pvalue in zip(evaluated, adjusted, strict=True):

        def passes(part, minimum):
            return (
                part["positive_hits"] >= minimum
                and part["gap"] >= recipe["validation_and_test_min_gap"]
                and part["length_matched_gap"]
                >= recipe["validation_and_test_min_length_matched_gap"]
            )

        row["holm_adjusted_test_p"] = pvalue
        row["validation_pass"] = passes(row["validation"], recipe["validation_min_hits"])
        row["test_pass"] = (
            passes(row["reserved_test"], recipe["test_min_hits"])
            and pvalue <= recipe["holm_familywise_alpha"]
        )
        row["reproduced"] = row["validation_pass"] and row["test_pass"]
        row["interpretable_reproduced"] = row["reproduced"] and row["fit_qualified"]
    matrix = []
    families = list(dict.fromkeys(w["family"] for w in designs["9b"]))
    for key in MODELS:
        for k in (50, 100):
            for family in families:
                subset = [
                    r
                    for r in evaluated
                    if r["model_key"] == key and r["top_k"] == k and r["family"] == family
                ]
                replicated = [r for r in subset if r["interpretable_reproduced"]]
                matrix.append(
                    {
                        "model_key": key,
                        "top_k": k,
                        "family": family,
                        "family_ko": LABELS[family],
                        "n_selected": len(subset),
                        "n_reproduced": sum(r["reproduced"] for r in subset),
                        "n_fitqualified_reproduced": len(replicated),
                        "layers": ",".join(str(r["layer"]) for r in replicated),
                        "feature_ids": ",".join(str(r["feature_id"]) for r in replicated),
                    }
                )
    type_support = []
    for family in families:
        supported = {
            key: [
                k
                for k in (50, 100)
                if any(
                    r["model_key"] == key
                    and r["top_k"] == k
                    and r["family"] == family
                    and r["n_fitqualified_reproduced"] > 0
                    for r in matrix
                )
            ]
            for key in MODELS
        }
        type_support.append(
            {
                "family": family,
                "family_ko": LABELS[family],
                "models_with_support": [key for key, ks in supported.items() if ks],
                "models_with_both_SAE_variants": [
                    key for key, ks in supported.items() if len(ks) == 2
                ],
                "supported_variants_by_model": supported,
            }
        )
    summary = {
        "status": "complete",
        "models": list(MODELS),
        "n_inputs_per_model": 1440,
        "n_base_situations": 360,
        "types": 12,
        "n_SAE_checkpoints": 320,
        "n_discovery_layer_candidates": len(candidates),
        "n_preselected_hypotheses": len(evaluated),
        "n_reproduced": sum(r["reproduced"] for r in evaluated),
        "n_fitqualified_reproduced": sum(r["interpretable_reproduced"] for r in evaluated),
        "n_fitqualified_checkpoints": sum(r["fit_qualified"] for r in fits),
        "type_support": type_support,
        "recipe": recipe,
        "feature_selection_sha256": sha(freeze_path),
        "scope": (
            "Observed type/template association across held-out situations; no causal intervention."
        ),
        "same_ID_across_models_or_layers_means_same_feature": False,
    }
    dump(output / "summary.json", summary)
    dump(output / "features.json", {"features": evaluated})
    csv_write(output / "type_model_SAE_matrix.csv", matrix)
    csv_write(output / "SAE_fit.csv", fits)
    flat = []
    for row in evaluated:
        flat.append(
            {
                **{
                    k: v
                    for k, v in row.items()
                    if k
                    not in {"validation", "reserved_test", "site_diagnostics", "token_examples"}
                },
                **{
                    "validation_" + k: v
                    for k, v in row["validation"].items()
                    if not isinstance(v, list)
                },
                **{
                    "test_" + k: v
                    for k, v in row["reserved_test"].items()
                    if not isinstance(v, list)
                },
            }
        )
    csv_write(output / "features.csv", flat)
    write_html(output, summary, evaluated, matrix)
    print(json.dumps({k: v for k, v in summary.items() if k not in {"recipe", "type_support"}}))


def write_html(output, summary, features, matrix):
    e = html.escape
    parts = [
        "<!doctype html><html lang='ko'><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width,initial-scale=1'>",
        "<title>유형별 SAE feature</title><style>",
        "body{max-width:1200px;margin:30px auto;padding:0 16px;font:16px/1.6 system-ui}",
        "table{border-collapse:collapse;width:100%}td,th{border:1px solid #ddd;padding:8px}",
        "details{padding:12px;border:1px solid #ccc;margin:12px 0;border-radius:6px}",
        "summary{cursor:pointer;font-weight:bold}code{background:#f1f3f6;padding:2px 5px}",
        ".note{background:#fff7df;padding:15px}.ok{background:#e3f5e9}pre{white-space:pre-wrap}",
        "</style><h1>유형별 공통 SAE feature</h1>",
        "<p>4모델 · 12유형×30상황×4조건 · 전층 · 공식 두 SAE 종류 · 총320체크포인트.</p>",
        "<p class='note'>정오로 고르지 않았다. 유형별 한 원형 템플릿을 공유하므로 "
        "유형·템플릿 연관 후보이며 추론 기제의 인과 증거는 아니다. "
        "모델/SAE/층이 다르면 같은 번호도 다른 feature다.</p>",
        f"<p>발견용으로 고정한 {summary['n_preselected_hypotheses']}개 후보 중 "
        f"두 미사용 상황 분할에서 재현 {summary['n_reproduced']}개, "
        f"복원 품질 기준도 통과 {summary['n_fitqualified_reproduced']}개.</p>",
        "<p>표의 숫자는 재현·복원 기준을 모두 통과한 사전 선별 후보 수다. "
        "별개 추론 개념의 수가 아니며, 0은 해당 모델에 feature가 없다는 뜻이 아니다.</p>",
        "<table><tr><th>유형</th><th>2B K50/K100</th><th>9B K50/K100</th>"
        "<th>27B K50/K100</th><th>35B K50/K100</th></tr>",
    ]
    for family in LABELS:
        parts.append(f"<tr><th>{e(LABELS[family])}</th>")
        for key in MODELS:
            counts = [
                next(
                    r["n_fitqualified_reproduced"]
                    for r in matrix
                    if r["model_key"] == key and r["top_k"] == k and r["family"] == family
                )
                for k in (50, 100)
            ]
            parts.append(f"<td>{counts[0]} / {counts[1]}</td>")
        parts.append("</tr>")
    parts.append("</table><h2>후보별 실제 활성과 토큰 예시</h2>")
    for family in LABELS:
        parts.append(f"<details><summary>{e(LABELS[family])} · {e(family)}</summary>")
        for row in features:
            if row["family"] != family:
                continue
            parts.append(
                f"<details class={'ok' if row['interpretable_reproduced'] else 'candidate'}>"
                f"<summary>{e(row['model_key'])} · K{row['top_k']} · L{row['layer']} · "
                f"feature {row['feature_id']} · 재현 {row['reproduced']} · "
                f"복원 통과 {row['fit_qualified']}</summary>"
                f"<p><code>{e(row['feature_namespace'])}</code></p>"
            )
            for label, part in (
                ("발견", None),
                ("검증", row["validation"]),
                ("재확인", row["reserved_test"]),
            ):
                if part is None:
                    text = (
                        f"{row['discovery_positive_hits']}/18상황, "
                        f"다른 유형 {row['discovery_negative_hits']}/198"
                    )
                else:
                    text = (
                        f"{part['positive_hits']}/6상황, 다른 유형 "
                        f"{part['negative_hits']}/66, "
                        f"길이 대응 차이 {part['length_matched_gap']:.3f}"
                    )
                parts.append(f"<p>{label}: {e(text)}</p>")
            parts.append(
                f"<p>Holm 보정 p={row['holm_adjusted_test_p']:.4g}; "
                f"발견용 FVU={row['discovery_prompt_end_centered_FVU']}</p>"
            )
            for label, name in (
                ("해당 유형의 활성 토큰", "target_type_tokens"),
                ("다른 유형의 활성 토큰", "other_type_tokens"),
            ):
                parts.append(f"<h3>{label}</h3>")
                for token in row["token_examples"][name]:
                    parts.append(
                        f"<p>{e(token['case_id'])} · 위치 {token['token_position']} · "
                        f"<code>{e(token['token_text'])}</code> · 활성 {token['activation']:.4g}"
                        f"<br>{e(token['context'])}</p>"
                    )
            parts.append("</details>")
        parts.append("</details>")
    (output / "report.html").write_text("".join(parts) + "</html>\n", encoding="utf-8")


if __name__ == "__main__":
    main()
