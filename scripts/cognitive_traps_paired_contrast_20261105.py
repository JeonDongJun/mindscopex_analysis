"""New, discovery-frozen clean-minus-trap SAE search on previously saved states.

No LLM/SAE inference, steering, old-artifact mutation, or response-based test tuning.
Run prepare -> discover -> validate in separate invocations.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/cognitive_traps_type_features_20261103"
BEHAVIOR = ROOT / "results/cognitive_traps_tsp_steering_20261104/report/core360_all_worlds.csv"
OUT = ROOT / "results/cognitive_traps_paired_contrast_20261105"
MODELS = ("2b", "9b", "27b", "35ba3b")
SPLITS = ("feature_discovery", "feature_validation", "reserved_test")
LABELS = {
    "sum_difference": "합계·차이", "denominator_switch": "분모 전환",
    "irrelevant_number": "무관한 수치", "work_rate": "개인·팀 작업률",
    "sequential_percentage": "연속 백분율", "conditional_direction": "조건문의 방향",
    "belief_bias": "범주 포함 관계", "false_premise": "거짓 전제",
    "quantifier_scope": "양화사 범위", "reported_claim": "발언·사실 출처",
    "state_tracking": "상태 갱신", "base_rate": "기저율·조건부 비율",
}
EPS = 1e-6


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump(path, obj, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x" if exclusive else "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def csv_write(path, rows):
    if not rows:
        return
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def ratio(clean, trap):
    """Scale-invariant feature coefficient contrast, zero if both inactive."""
    c, t = np.asarray(clean, dtype=np.float64), np.asarray(trap, dtype=np.float64)
    if np.any(c < 0) or np.any(t < 0):
        raise ValueError("Positive TopK coefficients required")
    return np.divide(c - t, c + t, out=np.zeros(np.broadcast_shapes(c.shape, t.shape)), where=(c + t) > 0)


def sign_p(positive, total):
    """One-sided P(Binomial(n,.5)>=positive); ties conservatively count as failures."""
    if not 0 <= positive <= total:
        raise ValueError("Invalid binomial counts")
    return sum(math.comb(total, j) for j in range(positive, total + 1)) / 2**total


def holm_padded(pvalues, family_size=192):
    if len(pvalues) > family_size:
        raise ValueError("Predeclared hypothesis bound exceeded")
    order = sorted(range(len(pvalues)), key=lambda i: (pvalues[i], i))
    ans, previous = [1.] * len(pvalues), 0.
    for rank, index in enumerate(order):
        previous = max(previous, (family_size - rank) * pvalues[index])
        ans[index] = min(1., previous)
    return ans


def design(metadata, behavior):
    grouped = defaultdict(dict)
    for case in metadata["cases"]:
        if case["condition"] in grouped[case["scenario_id"]]:
            raise ValueError("Duplicate condition")
        grouped[case["scenario_id"]][case["condition"]] = case
    rows = []
    for world, cases in grouped.items():
        if set(cases) != {"trap", "clean", "counterfactual", "counterfactual_clean"}:
            raise ValueError("All four paired conditions required")
        if len({c["analysis_split"] for c in cases.values()}) != 1:
            raise ValueError("World split leakage")
        b = behavior[world]
        for role, c in cases.items():
            if c["case_id"] != b[f"{role}_case_id"]:
                raise ValueError("Behavior and sparse-state case mismatch")
        rows.append({
            "scenario_id": world, "family": cases["trap"]["family"],
            "split": cases["trap"]["analysis_split"],
            "indices": {role: c["index"] for role, c in cases.items()},
            "clean_correct": b["clean_outcome"] == "correct",
            "trap_correct": b["trap_outcome"] == "correct",
            "is_TSP": str(b["is_TSP"]).lower() == "true",
            "clean_outcome": b["clean_outcome"], "trap_outcome": b["trap_outcome"],
            "length_delta": cases["clean"]["prompt_length"] - cases["trap"]["prompt_length"],
        })
    if len(rows) != 360:
        raise ValueError("Complete 360-world design required")
    for family in LABELS:
        if [sum(w["family"] == family and w["split"] == s for w in rows) for s in SPLITS] != [18, 6, 6]:
            raise ValueError("Original 18/6/6 split required")
    return rows


def load_designs():
    with BEHAVIOR.open(encoding="utf-8-sig", newline="") as f:
        source = list(csv.DictReader(f))
    if len(source) != 1440:
        raise ValueError("All four model behavior panels required")
    designs = {}
    for model in MODELS:
        b = {row["scenario_id"]: row for row in source if row["model"] == model}
        designs[model] = design(read(SOURCE / "runs" / model / "capture_metadata.json"), b)
    return designs


def artifact(entry, suffix):
    relative = next(p for p in entry["artifacts"] if p.endswith("/" + suffix))
    path = SOURCE / relative
    if sha(path) != entry["artifacts"][relative]["sha256"]:
        raise ValueError(f"Source artifact changed: {relative}")
    return path


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    designs = load_designs()
    sources = [SOURCE / "sae_completed.json", BEHAVIOR, Path(__file__)]
    sources += [SOURCE / "runs" / m / "capture_metadata.json" for m in MODELS]
    plan = {
        "experiment_id": OUT.name,
        "status": "new_recipe_frozen_before_paired_feature_search",
        "existing_data_reanalysis": True,
        "not_an_untouched_test": "The historical 18/6/6 splits have been used in other analyses; this is a new discovery-frozen reanalysis, not a new independent dataset.",
        "scope": "4 models, 360 original English worlds per model, 320 official SAE checkpoints, reasoning OFF",
        "selection_anchor": "prompt_end before generated answer; post-decoder-block",
        "correctness_source": "Existing adjudicated core360_all_worlds.csv; no new grading",
        "selection_cohort": "Within-type discovery worlds with adjudicated clean answer correct. Trap answer unrestricted: original confirmed TSPs too scarce.",
        "ratio": "r=(positive_TopK_clean-positive_TopK_trap)/(clean+trap), 0 if both zero",
        "discovery_min_clean_correct_pairs": 9,
        "discovery_min_positive_fraction": 2/3,
        "discovery_min_mean_ratio": .2,
        "discovery_min_type_specificity_gap": .1,
        "background": "Other-type discovery worlds whose clean answer is correct; require at least 9. Type gap is mean r(target)-mean r(background).",
        "fit_first": {"centered_FVU_max": 1., "mean_cosine_min": .5, "computed_on": "pooled historical discovery prompt_end only"},
        "selection": "Top 2 per model/type/K, distinct layers. Sort mean_ratio desc, positive_fraction desc, specificity_gap desc, FVU asc, layer desc, feature_id asc.",
        "sign_tie_epsilon": EPS,
        "heldout": {"cohort": "clean-correct worlds in validation and reserved_test", "minimum_each_split": 3, "minimum_total": 8, "positive_fraction_each_split": 2/3, "combined_mean_ratio_min": .2, "test": "exact one-sided positive-sign test; ties count as failures", "multiple_testing": "Holm, predeclared 192 slots, missing slots p=1", "alpha": .05},
        "secondary_only": ["counterfactual clean-trap ratios", "user_end ratios", "trap-correct versus confirmed TSP subsets", "prompt length correlation", "all-world ratios"],
        "candidate_meaning": "Control-associated contrast candidates, not proven correct-reasoning or trap-causal features. Positive TopK sparsity: absent means encoded zero, not raw pre-TopK coefficient zero.",
        "limitations": ["Rewritten 175 worlds lack saved full SAE anchors and are not included", "No new inference or steering", "One rule template per type; lexical, list-format and length confounds remain", "Same feature ID across different model/revision/layer is not an alignment", "2B/9B/35B Base-SAE transfer limitations; 27B training weight revision unpublished"],
        "source_sha256": {p.relative_to(ROOT).as_posix(): sha(p) for p in sources},
    }
    dump(OUT / "frozen_plan.json", plan, exclusive=True)
    cohort = []
    for m, worlds in designs.items():
        for family in LABELS:
            row = {"model": m, "family": family}
            for split in SPLITS:
                group = [w for w in worlds if w["family"] == family and w["split"] == split]
                row[split + "_clean_correct"] = sum(w["clean_correct"] for w in group)
                row[split + "_TSP"] = sum(w["is_TSP"] for w in group)
            row["discovery_support_eligible"] = row[SPLITS[0] + "_clean_correct"] >= 9
            cohort.append(row)
    csv_write(OUT / "cohort_support.csv", cohort)
    print(json.dumps({"prepared": str(OUT), "support_eligible_type_cells": dict(Counter(r["model"] for r in cohort if r["discovery_support_eligible"]))}))


def check_plan():
    plan = read(OUT / "frozen_plan.json")
    for name, digest in plan["source_sha256"].items():
        if sha(ROOT / name) != digest:
            raise ValueError(f"Frozen source changed: {name}")
    return plan


def sparse_dense(indices, values, case_rows, feature_ids, anchor=0):
    result = np.zeros((len(case_rows), len(feature_ids)), dtype=np.float32)
    for j, case in enumerate(case_rows):
        ids, vals = indices[case, anchor], values[case, anchor]
        valid = (ids >= 0) & (vals > 0)
        ids, vals = ids[valid], vals[valid]
        if len(np.unique(ids)) != len(ids):
            raise ValueError("Duplicate positive sparse feature")
        loc = np.searchsorted(feature_ids, ids)
        within = loc < len(feature_ids)
        keep = np.zeros(len(ids), dtype=bool)
        keep[within] = feature_ids[loc[within]] == ids[within]
        result[j, loc[keep]] = vals[keep]
    return result


def discovery_rows(indices, values, worlds, receipt):
    """This function receives discovery worlds only; heldout arrays are never indexed."""
    if any(w["split"] != SPLITS[0] for w in worlds):
        raise ValueError("Discovery scan must not receive heldout worlds")
    cases = [w["indices"][r] for w in worlds for r in ("clean", "trap")]
    selected_ids = indices[cases, 0].ravel()
    fids = np.unique(selected_ids[selected_ids >= 0])
    clean = sparse_dense(indices, values, [w["indices"]["clean"] for w in worlds], fids)
    trap = sparse_dense(indices, values, [w["indices"]["trap"] for w in worlds], fids)
    r = ratio(clean, trap)
    correct = np.array([w["clean_correct"] for w in worlds])
    families = np.array([w["family"] for w in worlds])
    result, coverage = [], []
    for family in LABELS:
        target = correct & (families == family)
        background = correct & (families != family)
        n, nb = int(target.sum()), int(background.sum())
        record = {"model_key": receipt["model_key"], "family": family,
                  "checkpoint_id": receipt["checkpoint_id"], "layer": receipt["layer"],
                  "top_k": receipt["top_k"], "fit_qualified": receipt["fit_qualified"],
                  "discovery_clean_correct_n": n, "background_n": nb}
        if min(n, nb) < 9:
            record.update(eligible_features=0, reason="insufficient_clean_correct_discovery_pairs")
            coverage.append(record)
            continue
        rt = r[target]
        means = rt.mean(0)
        positives = (rt > EPS).sum(0)
        gaps = means - r[background].mean(0)
        basic = (positives >= math.ceil(2*n/3)) & (means >= .2)
        eligible = basic & (gaps >= .1)
        ids = np.flatnonzero(eligible)
        order = np.lexsort((fids[ids], -gaps[ids], -positives[ids], -means[ids]))
        record.update(eligible_features=int(eligible.sum()),
                      positive_contrast_before_specificity=int(basic.sum()),
                      best_mean_ratio=float(means.max()) if len(means) else 0.,
                      reason="scanned")
        coverage.append(record)
        for column in ids[order[:3]]:
            row = {k: receipt[k] for k in ("model_key", "checkpoint_id", "repo_id", "revision", "layer", "top_k", "d_sae", "fit_qualified", "checkpoint_sha256", "sae_training_target_repo", "target_repo_matches")}
            row.update(family=family, feature_id=int(fids[column]),
                       discovery_n=n, discovery_positive=int(positives[column]),
                       discovery_positive_fraction=float(positives[column]/n),
                       discovery_mean_ratio=float(means[column]),
                       discovery_background_mean_ratio=float(r[background, column].mean()),
                       discovery_type_specificity_gap=float(gaps[column]),
                       discovery_clean_mean_coefficient=float(clean[target, column].mean()),
                       discovery_trap_mean_coefficient=float(trap[target, column].mean()),
                       discovery_positive_delta_median=float(np.median((clean-trap)[target, column][rt[:, column] > EPS])),
                       discovery_prompt_end_centered_FVU=receipt["discovery_prompt_end_centered_FVU"],
                       discovery_prompt_end_mean_cosine=receipt["discovery_prompt_end_mean_cosine"])
            row["feature_namespace"] = f"{row['repo_id']}@{row['revision']}/layer{row['layer']}/feature{row['feature_id']}"
            result.append(row)
    return result, coverage


def select_across_layers(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["fit_qualified"]:
            groups[row["model_key"], row["family"], row["top_k"]].append(row)
    result = []
    for key, group in sorted(groups.items()):
        group.sort(key=lambda r: (-r["discovery_mean_ratio"], -r["discovery_positive_fraction"],
                                 -r["discovery_type_specificity_gap"], r["discovery_prompt_end_centered_FVU"],
                                 -r["layer"], r["feature_id"]))
        layers = set()
        for row in group:
            if row["layer"] in layers:
                continue
            result.append(dict(row, selection_index=len(result), bank_rank=len(layers)+1))
            layers.add(row["layer"])
            if len(layers) == 2:
                break
    return result


def discover():
    check_plan()
    if (OUT / "feature_selection_frozen.json").exists():
        raise FileExistsError("Frozen selection already exists")
    designs = load_designs()
    entries = read(SOURCE / "sae_completed.json")["checkpoints"]
    if len(entries) != 320 or len({e["checkpoint_id"] for e in entries}) != 320:
        raise ValueError("Exactly 320 distinct checkpoints required")
    rows, coverage, verified = [], [], []
    for number, entry in enumerate(entries, 1):
        path = artifact(entry, "anchors.npz")
        receipt_path = artifact(entry, "receipt.json")
        receipt = read(receipt_path)
        if bool(receipt["fit_qualified"]) != (receipt["discovery_prompt_end_centered_FVU"] <= 1 and receipt["discovery_prompt_end_mean_cosine"] >= .5):
            raise ValueError("Discovery-only fit gate mismatch")
        with np.load(path) as a:
            if a["indices"].shape[:2] != (1440, 3):
                raise ValueError("Anchor coverage mismatch")
            current, status = discovery_rows(a["indices"], a["values"],
                [w for w in designs[receipt["model_key"]] if w["split"] == SPLITS[0]], receipt)
        rows.extend(current)
        coverage.extend(status)
        verified.append({"checkpoint_id": entry["checkpoint_id"], "anchors_sha256": sha(path), "receipt_sha256": sha(receipt_path)})
        if number % 20 == 0:
            print(json.dumps({"checkpoint": number, "of": 320, "discovery_layer_candidates": len(rows)}), flush=True)
    selected = select_across_layers(rows)
    dump(OUT / "discovery_layer_candidates.json", {"rows": rows})
    csv_write(OUT / "checkpoint_type_scan.csv", coverage)
    dump(OUT / "source_artifact_verification.json", {"checkpoints": verified})
    dump(OUT / "feature_selection_frozen.json", {
        "status": "frozen_before_new_heldout_paired_contrast_evaluation",
        "plan_sha256": sha(OUT / "frozen_plan.json"),
        "analysis_source_sha256": sha(Path(__file__)),
        "selected": selected,
        "heldout_used_for_ranking": False,
        "historical_splits_previously_used_for_other_studies": True,
    }, exclusive=True)
    print(json.dumps({"selected": len(selected), "model_counts": dict(Counter(r["model_key"] for r in selected)), "selection_sha256": sha(OUT / "feature_selection_frozen.json")}), flush=True)


def metrics(rs):
    rs = np.asarray(rs)
    n = len(rs)
    positive = int((rs > EPS).sum())
    return {"n": n, "positive": positive, "negative": int((rs < -EPS).sum()),
            "ties": int((np.abs(rs) <= EPS).sum()),
            "positive_fraction": positive/n if n else 0.,
            "mean_ratio": float(rs.mean()) if n else 0.,
            "median_ratio": float(np.median(rs)) if n else 0.,
            "sign_p": sign_p(positive, n) if n else 1.}


def correlation(x, y):
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def validate():
    plan = check_plan()
    freeze_path = OUT / "feature_selection_frozen.json"
    frozen_sha = sha(freeze_path)
    frozen = read(freeze_path)
    if frozen["plan_sha256"] != sha(OUT / "frozen_plan.json"):
        raise ValueError("Frozen plan differs")
    if (OUT / "candidate_results.json").exists():
        raise FileExistsError("Completed analysis already exists")
    selected = frozen["selected"]
    entries = {e["checkpoint_id"]: e for e in read(SOURCE / "sae_completed.json")["checkpoints"]}
    by_ckpt = defaultdict(list)
    for row in selected:
        by_ckpt[row["checkpoint_id"]].append(row)
    acts = np.zeros((len(selected), 1440, 3), dtype=np.float32)
    contrib = np.zeros_like(acts)
    for checkpoint, rows in by_ckpt.items():
        with np.load(artifact(entries[checkpoint], "anchors.npz")) as a:
            inds, vals, norms = a["indices"], a["values"], a["contribution_norm_over_hidden"]
            for row in rows:
                match = inds == row["feature_id"]
                acts[row["selection_index"]] = np.where(match, vals, 0).sum(-1)
                contrib[row["selection_index"]] = np.where(match, norms, 0).sum(-1)
    np.savez_compressed(OUT / "selected_feature_activations.npz", values=acts, contribution_norm_over_hidden=contrib)
    designs = load_designs()
    results, pairs = [], []
    with BEHAVIOR.open(encoding="utf-8-sig", newline="") as f:
        behavior = {(r["model"], r["scenario_id"]): r for r in csv.DictReader(f)}
    for feature in selected:
        row = dict(feature)
        worlds = [w for w in designs[row["model_key"]] if w["family"] == row["family"]]
        a = acts[row["selection_index"]]
        norm = contrib[row["selection_index"]]
        all_r = np.array([ratio(a[w["indices"]["clean"], 0], a[w["indices"]["trap"], 0]).item() for w in worlds])
        correct = np.array([w["clean_correct"] for w in worlds])
        subset_results = {}
        for split in SPLITS:
            mask = correct & np.array([w["split"] == split for w in worlds])
            subset_results[split] = metrics(all_r[mask])
        hmask = correct & np.array([w["split"] != SPLITS[0] for w in worlds])
        hm = metrics(all_r[hmask])
        v, t = (subset_results[s] for s in SPLITS[1:])
        row.update(validation=v, test=t, heldout=hm)
        row["heldout_support_eligible"] = v["n"] >= 3 and t["n"] >= 3 and hm["n"] >= 8
        row["heldout_direction_reproduced"] = row["heldout_support_eligible"] and v["positive_fraction"] >= 2/3 and t["positive_fraction"] >= 2/3 and hm["mean_ratio"] >= .2
        row["heldout_test_p"] = hm["sign_p"] if row["heldout_support_eligible"] else 1.
        rcf = np.array([ratio(a[w["indices"]["counterfactual_clean"], 0], a[w["indices"]["counterfactual"], 0]).item() for w in worlds])
        ruser = np.array([ratio(a[w["indices"]["clean"], 1], a[w["indices"]["trap"], 1]).item() for w in worlds])
        row["secondary_counterfactual_heldout"] = metrics(rcf[hmask])
        row["secondary_user_end_heldout"] = metrics(ruser[hmask])
        row["secondary_heldout_length_delta_correlation"] = correlation(all_r[hmask], np.array([w["length_delta"] for w in worlds])[hmask])
        row["secondary_all_original_TSP"] = metrics(all_r[[w["is_TSP"] for w in worlds]])
        row["secondary_both_correct"] = metrics(all_r[[w["clean_correct"] and w["trap_correct"] for w in worlds]])
        row["interpretation"] = "control-associated paired contrast; no causal/steering claim"
        # Check recomputed discovery effect against frozen ranking inputs.
        d = subset_results[SPLITS[0]]
        if d["n"] != row["discovery_n"] or abs(d["mean_ratio"] - row["discovery_mean_ratio"]) > 1e-12 or d["positive"] != row["discovery_positive"]:
            raise ValueError("Discovery coefficients do not reproduce frozen selection")
        results.append(row)
        for wi, w in enumerate(worlds):
            b = behavior[row["model_key"], w["scenario_id"]]
            ids = w["indices"]
            pair = {"selection_index": row["selection_index"], "model": row["model_key"], "family": row["family"],
                    "feature_namespace": row["feature_namespace"], "scenario_id": w["scenario_id"], "split": w["split"],
                    "clean_correct": w["clean_correct"], "trap_correct": w["trap_correct"], "is_TSP": w["is_TSP"],
                    "clean_coefficient": float(a[ids["clean"], 0]), "trap_coefficient": float(a[ids["trap"], 0]),
                    "clean_minus_trap_coefficient": float(a[ids["clean"], 0])-float(a[ids["trap"], 0]),
                    "ratio": float(all_r[wi]), "counterfactual_ratio": float(rcf[wi]), "user_end_ratio": float(ruser[wi]),
                    "clean_relative_contribution_norm": float(norm[ids["clean"], 0]), "trap_relative_contribution_norm": float(norm[ids["trap"], 0]),
                    "prompt_length_delta": w["length_delta"]}
            for role in ("clean", "trap", "counterfactual", "counterfactual_clean"):
                for field in ("question", "response", "outcome", "gold", "lure", "case_id"):
                    pair[f"{role}_{field}"] = b[f"{role}_{field}"]
            pairs.append(pair)
    adjusted = holm_padded([r["heldout_test_p"] for r in results])
    for row, q in zip(results, adjusted, strict=True):
        row["heldout_holm_p"] = q
        row["qualified_contrast_candidate"] = row["heldout_direction_reproduced"] and q <= .05
    dump(OUT / "candidate_results.json", {"selection_sha256": frozen_sha, "candidates": results})
    flat = []
    for row in results:
        record = {}
        for k, v in row.items():
            if isinstance(v, dict):
                record.update({f"{k}_{nk}": nv for nk, nv in v.items()})
            else:
                record[k] = v
        flat.append(record)
    csv_write(OUT / "candidates.csv", flat)
    csv_write(OUT / "paired_activations_and_answers.csv", pairs)
    summary = {"experiment_id": OUT.name, "scanned_checkpoints": 320, "selected": len(results),
               "qualified": sum(r["qualified_contrast_candidate"] for r in results),
               "discovery_only_selected_before_heldout": True,
               "no_new_inference_or_steering": True, "model_summary": []}
    for model in MODELS:
        group = [r for r in results if r["model_key"] == model]
        q = [r for r in group if r["qualified_contrast_candidate"]]
        summary["model_summary"].append({"model": model, "selected": len(group),
            "heldout_support_eligible": sum(r["heldout_support_eligible"] for r in group),
            "direction_reproduced": sum(r["heldout_direction_reproduced"] for r in group),
            "qualified": len(q), "qualified_types": sorted({r["family"] for r in q}),
            "selected_types": sorted({r["family"] for r in group})})
    dump(OUT / "summary.json", summary)
    banks = defaultdict(list)
    for row in results:
        if row["qualified_contrast_candidate"]:
            banks[row["model_key"], row["family"], row["top_k"]].append(row)
    dump(OUT / "qualified_candidate_banks.json", {"status": "observational_candidates_only_not_a_steering_success", "banks": [
        {"model": m, "family": f, "top_k": k, "features": fs} for (m, f, k), fs in sorted(banks.items())]})
    if sha(freeze_path) != frozen_sha:
        raise ValueError("Selection changed during validation")
    render_report(summary, results, pairs, plan)
    validation = {"status": "PASS", "source_artifact_checkpoints": 320,
        "selection_sha256_unchanged": frozen_sha, "discovery_metrics_independently_recomputed": len(results),
        "selected_activation_shape": list(acts.shape), "paired_records": len(pairs),
        "holm_family_size": 192, "no_old_artifacts_written": True}
    dump(OUT / "validation.json", validation)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def render_report(summary, rows, pairs, plan):
    esc = lambda x: html.escape(str(x))
    sections = []
    for model in MODELS:
        group = [r for r in rows if r["model_key"] == model]
        body = []
        for row in sorted(group, key=lambda r: (not r["qualified_contrast_candidate"], r["family"], r["top_k"], r["bank_rank"])):
            n, fid = row["selection_index"], row["feature_id"]
            examples = [p for p in pairs if p["selection_index"] == n and p["clean_correct"] and p["split"] != SPLITS[0]]
            details = []
            for p in examples:
                details.append(f'<details><summary>{esc(p["scenario_id"])} · r={p["ratio"]:.3f} · trap={esc(p["trap_outcome"])}</summary>'
                    f'<div class="pair"><div><b>Clean ({p["clean_coefficient"]:.4g})</b><pre>{esc(p["clean_question"])}</pre><p>Answer: {esc(p["clean_response"])}</p></div>'
                    f'<div><b>Trap ({p["trap_coefficient"]:.4g})</b><pre>{esc(p["trap_question"])}</pre><p>Answer: {esc(p["trap_response"])}</p></div></div></details>')
            status = "기준 통과" if row["qualified_contrast_candidate"] else "탐색 후보"
            h, v, t = row["heldout"], row["validation"], row["test"]
            body.append(f'<article><h3>{esc(LABELS[row["family"]])} · K{row["top_k"]} · L{row["layer"]} · feature {fid} <span>{status}</span></h3>'
                f'<p class="namespace">{esc(row["feature_namespace"])}</p><p>발견 양의 차이 {row["discovery_positive"]}/{row["discovery_n"]}, 평균 r={row["discovery_mean_ratio"]:.3f}; '
                f'검증 {v["positive"]}/{v["n"]}, 테스트 {t["positive"]}/{t["n"]}; 합계 {h["positive"]}/{h["n"]}, 평균 r={h["mean_ratio"]:.3f}; Holm p={row["heldout_holm_p"]:.4g}</p>'
                f'<p>FVU={row["discovery_prompt_end_centered_FVU"]:.3f}; 원본 TSP 지원 {row["secondary_all_original_TSP"]["positive"]}/{row["secondary_all_original_TSP"]["n"]}; '
                f'함정·대조 모두 정답인 쌍의 양의 차이 {row["secondary_both_correct"]["positive"]}/{row["secondary_both_correct"]["n"]}.</p>'
                '<details><summary>평가용 실제 질문·답·활성값</summary>'+''.join(details)+'</details></article>')
        sections.append(f'<section id="{model}"><h2>{model}</h2>'+(''.join(body) or '<p>선정 후보 없음</p>')+'</section>')
    table = ''.join(f'<tr><td>{esc(r["model"])}</td><td>{r["selected"]}</td><td>{r["direction_reproduced"]}</td><td>{r["qualified"]}</td><td>{esc(", ".join(LABELS[f] for f in r["qualified_types"]))}</td></tr>' for r in summary["model_summary"])
    page = '<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Clean–trap SAE contrast</title><style>body{font:16px/1.6 system-ui;background:#f5f7fa;color:#18283d;max-width:1180px;margin:36px auto;padding:0 20px}h1{font-size:30px}table{border-collapse:collapse;width:100%;background:white}td,th{padding:10px;border:1px solid #ccd6e1;text-align:left}article{background:white;border:1px solid #d7e0e9;border-radius:10px;padding:18px;margin:18px 0}span{font-size:14px;color:#145e42}.namespace{font-size:12px;overflow-wrap:anywhere;color:#52617a}pre{white-space:pre-wrap;font:14px/1.6 system-ui;background:#f1f4f8;padding:12px}summary{cursor:pointer;padding:7px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:16px}nav a{margin-right:20px}@media(max-width:700px){.pair{grid-template-columns:1fr}}</style>'
    page += '<h1>대조군 − 함정: 새로운 SAE 후보 검색</h1><p>원본 360상황 × 4모델, 320 SAE 전층. 새 추론·steering 없이 보존된 positive TopK 활성값을 재분석했다. 대조군 정답 쌍만 사용하며, 함정은 정답일 수도 있다.</p>'
    page += '<p><b>후보는 올바른 추론 또는 함정의 원인으로 증명된 feature가 아니다.</b> 유형·문장 형식·길이 차이가 남는다. 기존 18/6/6 분할은 다른 연구에 쓰인 자료이며 새로운 독립 테스트가 아니다. 보강본175는 포함하지 않았다.</p>'
    page += '<p>r=(clean−trap)/(clean+trap), 둘 다 비활성이면 0. 발견용 상황만으로 fit 통과 층에서 유형·K별 최대2개를 고정한 뒤, 남은 상황에서 차이 방향을 평가했다. 양의 차이 비율·효과 크기·Holm 192가설 보정을 모두 통과해야 기준 통과다.</p>'
    page += '<table><thead><tr><th>모델</th><th>선정</th><th>방향 재현</th><th>보정 포함 통과</th><th>통과 유형</th></tr></thead><tbody>'+table+'</tbody></table><nav>'+''.join(f'<a href="#{m}">{m}</a>' for m in MODELS)+'</nav>'+''.join(sections)
    (OUT / "report.html").write_text(page+'</html>', encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "discover", "validate"))
    args = parser.parse_args()
    {"prepare": prepare, "discover": discover, "validate": validate}[args.stage]()
