"""Export recent completed results for presentation, without GPU or source mutation."""

from __future__ import annotations

import csv
import hashlib
import html
import json
import sys
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.report_cat_component_precision_20261006 import (  # noqa: E402
    _safe_evidence,
    cat_component_precision_overview,
    cat_component_precision_section,
)

OUT = ROOT / "results/analysis/presentation"
SELECT = (
    "l55_strength_precision_curve",
    "9b_counterfactual_type_screen",
    "9b_clean_clarification_screen",
    "9b_structural_numeric_screen_v2_c01",
    "9b_structural_numeric_screen_v2_c02",
    "9b_structural_numeric_screen_v2_c03",
    "9b_cached_type_causal_l15",
    "9b_cached_type_causal_l23",
    "9b_cached_type_causal_l27",
    "l55_fixed_direction_transfer_relation",
    "l55_fixed_direction_transfer_role",
    "l55_fixed_direction_transfer_premise",
    "l55_fixed_direction_transfer_familiar",
    "l55_cat_component_precision_c01",
    "l55_cat_component_precision_c02",
    "l55_cat_component_precision_c03",
)


def load(path):
    return json.loads(Path(path).read_bytes())


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def find_run(suffix):
    found = [p for p in (ROOT / "results/runs").glob("20261006-*")
             if p.name.endswith("research_20261006_greedy_" + suffix)
             and (p / "analysis.json").is_file()]
    if len(found) != 1:
        raise ValueError("Exactly_one_completed_analysis_required_" + suffix)
    return found[0]


def verify_files(run):
    """Rehash FULL ZIP, manifest and every extracted member; no tensor reanalysis claim."""
    receipt, analysis = load(run / "collection_receipt.json"), load(run / "analysis.json")
    archive = run / "artifacts.zip"
    sha = digest(archive.read_bytes())
    if receipt.get("scope") != "full" or receipt.get("archive_sha256") != sha:
        raise ValueError("Exact_FULL_archive_receipt_required")
    manifest = load(run / "artifacts/artifact_manifest.json")
    if type(manifest.get("job_returncode")) is not int or manifest["job_returncode"] != 0:
        raise ValueError("Completed_remote_job_required")
    expected = {r["name"]: r for r in manifest["files"]}
    if len(expected) != len(manifest["files"]):
        raise ValueError("Duplicate_manifest_member")
    expected["artifact_manifest.json"] = None
    hashes = {}
    with zipfile.ZipFile(archive) as z:
        if len(z.namelist()) != len(set(z.namelist())) or set(z.namelist()) != set(expected):
            raise ValueError("Exact_FULL_member_inventory_required")
        for name, metadata in expected.items():
            target = (run / "artifacts" / name).resolve()
            if not target.is_relative_to((run / "artifacts").resolve()) or target.is_symlink():
                raise ValueError("Scoped_regular_artifact_required")
            packed, extracted = z.read(name), target.read_bytes()
            actual = digest(packed)
            if packed != extracted or (metadata is not None and
                    (len(packed) != metadata["size"] or actual != metadata["sha256"])):
                raise ValueError("FULL_member_bytes_changed_" + name)
            hashes[name] = actual
    proof = (analysis.get("file_sha256") or analysis.get("summary", {}).get("audit", {})
             .get("file_sha256") or analysis.get("strength_precision_audit", {})
             .get("file_sha256") or analysis.get("fixed_direction_transfer_audit", {})
             .get("file_sha256"))
    if proof and any(hashes.get(name) != value for name, value in proof.items()):
        raise ValueError("Prior_scientific_audit_member_changed")
    return {"run_directory": run.relative_to(ROOT).as_posix(),
            "archive_sha256": sha, "analysis_sha256": digest((run / "analysis.json").read_bytes()),
            "full_member_count": len(hashes), "all_archived_and_extracted_bytes_verified": True,
            "scientific_tensor_audit": "previous_completed_auditor_preserved_not_recomputed",
            "file_sha256": hashes}


def write_csv(name, rows):
    if not rows:
        raise ValueError("No_rows_for_" + name)
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def behavior_counts(rows):
    result = []
    for on in (False, True):
        selected = [r for r in rows if r["enable_thinking"] is on]
        labels = Counter(
            "truncated" if r["hit_max_tokens"] else
            {"lure": "hypothesized_foil"}.get(
                r.get("evaluation_label", r["answer_label"]),
                r.get("evaluation_label", r["answer_label"]))
            for r in selected
        )
        if sum(labels[k] for k in ("correct", "hypothesized_foil", "other", "truncated")) \
                != len(selected):
            raise ValueError("All_behavior_rows_must_have_one_reported_label")
        result.append({"reasoning": "ON" if on else "OFF", "questions": len(selected),
                       "correct": labels["correct"],
                       "hypothesized_foil": labels["hypothesized_foil"],
                       "other": labels["other"], "truncated": labels["truncated"],
                       "generation_seconds": round(sum(r["elapsed_seconds"] for r in selected), 3)})
    return result


def behavior_svg(counts, title, filename):
    colors = {"correct": "#2e8b57", "hypothesized_foil": "#d25454",
              "other": "#75869a", "truncated": "#d69424"}
    labels = {"correct": "정답", "hypothesized_foil": "지정 오답",
              "other": "그 외 답", "truncated": "길이 제한"}
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="390" '
             'viewBox="0 0 1080 390"><rect width="1080" height="390" fill="white"/>',
             '<g font-family="Malgun Gothic, Arial, sans-serif" fill="#172333">',
             f'<text x="40" y="50" font-size="28">{html.escape(title)}</text>']
    for i, row in enumerate(counts):
        y, x = 100 + i * 90, 175
        parts.append(f'<text x="40" y="{y + 33}" font-size="23">추론 {row["reasoning"]}</text>')
        for key, color in colors.items():
            count = row[key]
            if count == 0:
                continue
            width = 800 * count / row["questions"]
            parts.append(f'<rect x="{x:.2f}" y="{y}" width="{width:.2f}" height="54" '
                         f'fill="{color}"/><text x="{x + width / 2:.2f}" y="{y + 35}" '
                         f'text-anchor="middle" fill="white" font-size="23">{count}</text>')
            x += width
        parts.append(f'<text x="990" y="{y + 35}" font-size="20">/{row["questions"]}</text>')
    for i, (key, color) in enumerate(colors.items()):
        x = 40 + 255 * i
        parts.append(f'<rect x="{x}" y="300" width="20" height="20" fill="{color}"/>'
                     f'<text x="{x + 30}" y="318" font-size="20">{labels[key]}</text>')
    parts.append('<text x="40" y="367" font-size="17">OFF 최대 64토큰 · ON 최대 4096토큰 '
                 '· 각 문항 각 조건 1회 · 길이 제한 별도 표시</text></g></svg>')
    (OUT / filename).write_text("\n".join(parts), encoding="utf8")


def behavior_png(counts, title, filename):
    """Static plots for presentation insertion; marks use the same counts as CSV."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(10.8, 3.9), dpi=180)
    fig.patch.set_facecolor("white")
    colors = {"correct": ("정답", "#2e8b57"),
              "hypothesized_foil": ("지정 오답", "#d25454"),
              "other": ("그 외 답", "#75869a"),
              "truncated": ("길이 제한", "#d69424")}
    for i, row in enumerate(counts):
        left = 0
        for key, (label, color) in colors.items():
            value = row[key]
            ax.barh(1 - i, value, left=left, color=color, height=.55,
                    label=label if i == 0 else None)
            if value:
                ax.text(left + value / 2, 1 - i, str(value), color="white",
                        ha="center", va="center", fontsize=16)
            left += value
        ax.text(row["questions"] + 1, 1 - i, f"/{row['questions']}", va="center", fontsize=13)
    ax.set_yticks([1, 0], ["추론 OFF", "추론 ON"], fontsize=14)
    ax.set_xlim(0, counts[0]["questions"] * 1.10)
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, fontsize=18, loc="left", pad=20)
    ax.legend(loc="upper center", bbox_to_anchor=(.45, -.04), ncol=4, frameon=False, fontsize=12)
    fig.text(.04, .04, "OFF 최대 64토큰 · ON 최대 4096토큰 · 각 문항 각 조건 1회", fontsize=10)
    fig.subplots_adjust(left=.15, right=.95, bottom=.27, top=.78)
    fig.savefig(OUT / filename, facecolor="white")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs = {suffix: find_run(suffix) for suffix in SELECT}
    evidence = {suffix: verify_files(run) for suffix, run in runs.items()}
    old = load(runs["9b_counterfactual_type_screen"] / "artifacts/baselines.json")
    expanded = [row for i in (1, 2, 3)
                for row in load(runs[f"9b_structural_numeric_screen_v2_c0{i}"]
                                / "artifacts/baselines.json")]
    metrics = {"as_of_kst": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
               "experiment_date": "2026-10-06", "old_68_behavior": behavior_counts(old),
               "new_96_behavior": behavior_counts(expanded)}
    behavior = [{"dataset": dataset, **row} for dataset, counts in
                (("existing_68", metrics["old_68_behavior"]),
                 ("new_structural_96", metrics["new_96_behavior"])) for row in counts]
    write_csv("behavior_counts.csv", behavior)
    typed = []
    for dataset, rows in (("existing_68", old), ("new_structural_96", expanded)):
        for kind in ("relation", "premise", "role", "familiar"):
            for row in behavior_counts([r for r in rows if r["primary_type"] == kind]):
                typed.append({"dataset": dataset, "type": kind, **row})
    write_csv("behavior_by_type.csv", typed)
    component_runs, component_rows, counters = [], [], []
    for chunk in (1, 2, 3):
        run = runs[f"l55_cat_component_precision_c0{chunk}"]
        a = load(run / "analysis.json")
        rows, attempts = load(run / "artifacts/response_ledger.json"), load(
            run / "artifacts/attempt_ledger.json")
        cases = load(run / "artifacts/original_cohort.json")["cases"]
        a.update(cat_component_precision_case_rows=rows,
                 cat_component_precision_attempt_rows=attempts, cat_component_precision_cases=cases)
        if _safe_evidence(a) is None:
            raise ValueError("Complete_raw_component_recount_failed")
        component_runs.append(a)
        component_rows.extend({"chunk": chunk, "case_id": r["case_id"], "condition": r["condition"],
                               "phase": r["phase"], "bank": r["bank"], "fraction": r["fraction"],
                               "control_kind": r["control_kind"], "random_seed": r["random_seed"],
                               "answer": r["answer"], "correct_answer": r["correct_answer"],
                               "label": r["evaluation_label"],
                               "reasoning_tokens": r["reasoning_tokens"],
                               "output_tokens": r["output_tokens"],
                               "state_reused": r["generation_reused_noop"],
                               "actual_current_capture_calls":
                                   r["actual_capture_calls_this_condition"]}
                              for r in rows)
        s = a["summary"]
        counters.append({"chunk": chunk, "planned_slots": s["planned_generations_max"],
                         "actual_generations": s["total_generated_responses"],
                         "identical_state_reused": s["n_noop_reused"],
                         "zero_edit_reused": s["n_zero_edit_reused"],
                         "nonzero_equivalent_reused": s["n_equivalent_nonzero_reused"],
                         "unavailable": s["n_unavailable"],
                         "unique_inputs_across_all_chunks": 9,
                         "elapsed_seconds": s["elapsed_seconds"]})
    write_csv("cat_component_all_evaluated_conditions.csv", component_rows)
    write_csv("cat_component_execution_counts.csv", counters)
    # Full24 is repeated across chunks as a continuity control, not three new effects.
    deduplicated = {}
    for r in component_rows:
        if r["condition"] != "trap" or r["phase"] not in ("bf16_initial", "fp32_head"):
            continue
        key = tuple(r[k] for k in ("case_id", "phase", "bank", "fraction",
                                   "control_kind", "random_seed"))
        if key in deduplicated and any(deduplicated[key][k] != r[k] for k in
                                       ("answer", "label", "reasoning_tokens")):
            raise ValueError("Repeated_component_condition_changed")
        deduplicated.setdefault(key, r)
    trap = list(deduplicated.values())
    write_csv("cat_trap_deduplicated_conditions.csv", trap)
    summaries = []
    for phase in ("bf16_initial", "fp32_head"):
        for alpha in (1.25, 1.5):
            for bankkind in ("single_", "loo_"):
                rows = [r for r in trap if r["phase"] == phase and r["fraction"] == alpha
                        and r["control_kind"] == "main" and r["bank"].startswith(bankkind)]
                if len(rows) != 24:
                    raise ValueError("All_24_components_required")
                summaries.append({"phase": phase, "fraction": alpha, "bank_kind": bankkind,
                                  "features": 24, "correct_answers": sum(r["label"] == "correct"
                                                                           for r in rows),
                                  "noncorrect_feature_ids": [
                                      int(r["bank"].split("_")[1])
                                      for r in rows if r["label"] != "correct"]})
    metrics["cat_components"] = {"unique_inputs": 9, "cat_semantic_families": 1,
                                 "planned_slots": sum(r["planned_slots"] for r in counters),
                                 "actual_generations": sum(r["actual_generations"]
                                                           for r in counters),
                                 "identical_state_reused": sum(r["identical_state_reused"]
                                                               for r in counters),
                                 "unavailable": sum(r["unavailable"] for r in counters),
                                 "feature_summaries": summaries}
    component_html = ('<!doctype html><meta charset="utf-8"><title>고양이 특징 분해 결과</title>'
                      '<style>body{font:16px "Malgun Gothic",sans-serif;max-width:1300px;'
                      'margin:32px auto;color:#172333}table{border-collapse:collapse;width:100%}'
                      'td,th{border:1px solid #dce2e8;padding:8px;text-align:left}'
                      '.table-wrap{overflow:auto}.callout{background:#f2f5f8;padding:16px}'
                      'details{margin:18px 0}</style><h1>고양이 특징 분해 결과</h1>'
                      + cat_component_precision_overview(component_runs)
                      + "".join(cat_component_precision_section(a) for a in component_runs))
    (OUT / "CAT_COMPONENT_DETAILS.html").write_text(component_html, encoding="utf8")
    metrics["completed_selected_runs"] = len(runs)
    (OUT / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2),
                                      encoding="utf8")
    (OUT / "evidence_manifest.json").write_text(
        json.dumps({"as_of_kst": metrics["as_of_kst"], "sources": evidence},
                   ensure_ascii=False, indent=2), encoding="utf8")
    behavior_svg(metrics["old_68_behavior"], "기존 68문항의 답변 결과", "behavior_68.svg")
    behavior_svg(metrics["new_96_behavior"], "새 96문항의 답변 결과", "behavior_96.svg")
    behavior_png(metrics["old_68_behavior"], "기존 68문항의 답변 결과", "behavior_68.png")
    behavior_png(metrics["new_96_behavior"], "새 96문항의 답변 결과", "behavior_96.png")
    print(json.dumps({"output_directory": str(OUT), "completed_runs": len(runs),
                      "behavior": behavior, "component_summary": metrics["cat_components"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
