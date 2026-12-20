"""Situation-level feature prevalence, discovery-only ranking and exact holdout tests."""

from __future__ import annotations

import math
from collections import defaultdict

CONDITIONS = {"trap", "clean", "counterfactual", "counterfactual_clean"}
SPLITS = ("feature_discovery", "feature_validation", "reserved_test")


def build_design(metadata):
    grouped = defaultdict(list)
    for row in metadata["cases"]:
        grouped[row["scenario_id"]].append(row)
    worlds = []
    for world, rows in grouped.items():
        if len(rows) != 4 or {r["condition"] for r in rows} != CONDITIONS:
            raise ValueError("Every independent situation needs all4conditions")
        if len({r["analysis_split"] for r in rows}) != 1:
            raise ValueError("Situation leakage across feature splits")
        worlds.append(
            {
                "scenario_id": world,
                "family": rows[0]["family"],
                "split": rows[0]["analysis_split"],
                "case_indices": [r["index"] for r in rows],
                "mean_prompt_tokens": sum(r["prompt_length"] for r in rows) / 4,
            }
        )
    if len(worlds) != 360 or len({w["family"] for w in worlds}) != 12:
        raise ValueError("Complete360-situation,12-type panel required")
    for family in {w["family"] for w in worlds}:
        counts = [
            sum(w["family"] == family and w["split"] == split for w in worlds) for split in SPLITS
        ]
        if counts != [18, 6, 6]:
            raise ValueError("Original18/6/6 situation split required per type")
    return worlds


def world_hits(indices, values, worlds, width, anchor=0, minimum_conditions=3):
    import numpy as np

    if indices.shape != values.shape or indices.shape[:2] != (1440, 3):
        raise ValueError("Sparse case/anchor coverage differs")
    counts = np.zeros((len(worlds), width), dtype="uint8")
    for wi, world in enumerate(worlds):
        for case in world["case_indices"]:
            ids = indices[case, anchor]
            active = values[case, anchor] > 0
            chosen = ids[active]
            if (
                (chosen < 0).any()
                or (chosen >= width).any()
                or len(np.unique(chosen)) != len(chosen)
            ):
                raise ValueError("Invalid/duplicate active feature IDs")
            counts[wi, chosen] += 1
    return counts >= minimum_conditions


def discovery_candidates(hits, worlds, receipt, top_per_type=3):
    import numpy as np

    discovery = np.array([w["split"] == SPLITS[0] for w in worlds])
    result = []
    for family in dict.fromkeys(w["family"] for w in worlds):
        target = np.array([w["family"] == family for w in worlds])
        npos = int((discovery & target).sum())
        nneg = int((discovery & ~target).sum())
        positive = hits[discovery & target].sum(0, dtype="int32")
        negative = hits[discovery & ~target].sum(0, dtype="int32")
        numerator = positive * nneg - negative * npos
        eligible = (positive >= 9) & (negative <= nneg / 2) & (numerator >= 0.25 * npos * nneg)
        ids = eligible.nonzero()[0]
        rank = np.lexsort((ids, negative[ids], -positive[ids], -numerator[ids]))
        for feature in ids[rank[:top_per_type]]:
            result.append(
                {
                    "family": family,
                    "feature_id": int(feature),
                    "model_key": receipt["model_key"],
                    "top_k": receipt["top_k"],
                    "layer": receipt["layer"],
                    "checkpoint_id": receipt["checkpoint_id"],
                    "repo_id": receipt["repo_id"],
                    "revision": receipt["revision"],
                    "fit_qualified": receipt["fit_qualified"],
                    "discovery_positive_hits": int(positive[feature]),
                    "discovery_n_positive": npos,
                    "discovery_negative_hits": int(negative[feature]),
                    "discovery_n_negative": nneg,
                    "discovery_coverage": float(positive[feature] / npos),
                    "discovery_background": float(negative[feature] / nneg),
                    "discovery_gap": float(numerator[feature] / (npos * nneg)),
                }
            )
    return result


def select_across_layers(candidates, maximum=5, per_layer=2):
    grouped = defaultdict(list)
    for row in candidates:
        grouped[row["model_key"], row["top_k"], row["family"]].append(row)
    result = []
    for key in sorted(grouped):
        ordered = sorted(
            grouped[key],
            key=lambda r: (
                -r["discovery_gap"],
                -r["discovery_coverage"],
                r["discovery_background"],
                r["layer"],
                r["feature_id"],
            ),
        )
        used = defaultdict(int)
        kept = 0
        for row in ordered:
            if used[row["layer"]] >= per_layer:
                continue
            result.append(row)
            used[row["layer"]] += 1
            kept += 1
            if kept == maximum:
                break
    return result


def fisher_greater(positive_hits, positive_n, negative_hits, negative_n):
    """Exact one-sided conditional hypergeometric probability; no asymptotic test."""
    total = positive_n + negative_n
    active = positive_hits + negative_hits
    denominator = math.comb(total, positive_n)
    return min(
        1.0,
        sum(
            math.comb(active, i) * math.comb(total - active, positive_n - i) / denominator
            for i in range(positive_hits, min(positive_n, active) + 1)
            if 0 <= positive_n - i <= total - active
        ),
    )


def holm_adjust(pvalues):
    order = sorted(range(len(pvalues)), key=lambda i: (pvalues[i], i))
    result = [1.0] * len(pvalues)
    previous = 0.0
    for rank, index in enumerate(order):
        previous = max(previous, (len(pvalues) - rank) * pvalues[index])
        result[index] = min(1.0, previous)
    return result


def split_metrics(active_worlds, worlds, family, split, negative_ratio=3):
    positive = [i for i, w in enumerate(worlds) if w["family"] == family and w["split"] == split]
    negative = [i for i, w in enumerate(worlds) if w["family"] != family and w["split"] == split]
    available = set(negative)
    matched = []
    for index in sorted(positive, key=lambda i: worlds[i]["scenario_id"]):
        nearest = sorted(
            available,
            key=lambda i: (
                abs(worlds[i]["mean_prompt_tokens"] - worlds[index]["mean_prompt_tokens"]),
                worlds[i]["scenario_id"],
            ),
        )[:negative_ratio]
        matched.extend(nearest)
        available.difference_update(nearest)
    npos, nneg = len(positive), len(negative)
    pos = sum(bool(active_worlds[i]) for i in positive)
    neg = sum(bool(active_worlds[i]) for i in negative)
    mneg = sum(bool(active_worlds[i]) for i in matched)
    return {
        "positive_hits": pos,
        "positive_n": npos,
        "negative_hits": neg,
        "negative_n": nneg,
        "positive_coverage": pos / npos,
        "background_coverage": neg / nneg,
        "gap": pos / npos - neg / nneg,
        "matched_negative_hits": mneg,
        "matched_negative_n": len(matched),
        "length_matched_gap": pos / npos - mneg / len(matched),
        "p_one_sided": fisher_greater(pos, npos, neg, nneg),
        "length_matched_worlds": [worlds[i]["scenario_id"] for i in matched],
    }
