"""Convert the assembled canonical-trap set into a committed lure dataset.

The Qwen pipeline (teacher-forced margin in ``research_experiments``, constrained
binary choice in ``crt_text_responses``) loads datasets from
``src/mindscopex_analysis/data`` through ``lure_datasets.py``, so the assembled
file with its measurement metadata is normalised into that schema here.

Mapping choices:

    family     the famous problem's family (months / widgets / brick / ...), so
               family-stratified splits keep surfaces of one meme together
    pair_id    the seed id
    condition  the surface (original / backgrounded / focused)
    note       carries the measured frontier status, so analyses can slice by
               validated_firing / silent_probe without re-joining files

Every seed and every surface is kept, including silent probes: on Qwen the whole
point is to measure where weaker models fire that the frontier does not.

Usage:
    uv run python scripts/build_canonical_traps_dataset.py
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from openrouter_common import read_json, write_json  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results" / "canonical_traps_final" / "items.json"
FROZEN = ROOT / "experiments/assets/canonical_traps_v1"
USE_FROZEN = not SOURCE.exists()
if USE_FROZEN:
    SOURCE = FROZEN / "items.json"
QWEN_REPORT = ROOT / "results" / "canonical_traps_final" / "qwen_report.json"
DESTINATION = ROOT / "src" / "mindscopex_analysis" / "data" / "canonical_traps_v1.json"

# A backgrounded margin of +1 nat is an e-fold preference for the memorised
# answer, and the measured seeds separate cleanly around it (ten above, three
# between 0 and 1, ten at or below 0). Seeds at or below 0 have no lure
# preference left to ablate, so they are controls, not trap items.
QWEN_FIRES_NATS = 1.0


def family_of(seed_id: str) -> str:
    return seed_id.split("_")[0]


def validate_surfaces(items: list[dict[str, Any]]) -> None:
    """Reject a source set whose surfaces or families break the study's contract.

    Three invariants, each of which failed silently at least once before:

    ``family`` must partition the seeds exactly as ``famous_problem`` does.
    Family is the split-stratification and leakage unit, so two seeds built on
    one meme must share it and two seeds on different memes must not. The
    seed-prefix derivation happens to satisfy this today; nothing enforced it.

    Every seed needs both edited surfaces. ``backgrounded`` and ``focused``
    carry the same answer mapping and differ only in where the edit sits, which
    is the whole contrast.

    Every family needs exactly one ``original``. It is a property of the famous
    problem, not of the seed, and it is the sign-flip twin: without it a seed
    is dropped from the specificity test without comment.
    """

    by_seed: dict[str, set[str]] = {}
    seed_family: dict[str, str] = {}
    seed_famous: dict[str, str] = {}
    for item in items:
        seed = item["seed_id"]
        by_seed.setdefault(seed, set()).add(item["variant"])
        seed_family[seed] = family_of(seed)
        seed_famous[seed] = item["famous_problem"]

    famous_to_families: dict[str, set[str]] = {}
    family_to_famous: dict[str, set[str]] = {}
    for seed, famous in seed_famous.items():
        famous_to_families.setdefault(famous, set()).add(seed_family[seed])
        family_to_famous.setdefault(seed_family[seed], set()).add(famous)
    split = {k: sorted(v) for k, v in famous_to_families.items() if len(v) > 1}
    merged = {k: sorted(v) for k, v in family_to_famous.items() if len(v) > 1}
    if split:
        raise ValueError(f"one famous problem spread over several families: {split}")
    if merged:
        raise ValueError(f"one family covering several famous problems: {merged}")

    incomplete = {
        seed: sorted(variants)
        for seed, variants in by_seed.items()
        if not {"backgrounded", "focused"} <= variants
    }
    if incomplete:
        raise ValueError(f"seeds missing an edited surface: {incomplete}")

    originals: dict[str, list[str]] = {}
    for seed, variants in by_seed.items():
        if "original" in variants:
            originals.setdefault(seed_family[seed], []).append(seed)
    without = sorted(set(seed_family.values()) - set(originals))
    several = {k: sorted(v) for k, v in originals.items() if len(v) > 1}
    if without:
        raise ValueError(f"families with no original (sign-flip twin): {without}")
    if several:
        raise ValueError(f"families with more than one original: {several}")


def qwen27b_status(margin: float | None) -> str:
    """Label a seed by the phenomenon on the model the SAE study actually runs on.

    The committed ``status`` is a frontier measurement, but every mechanistic
    experiment runs on Qwen3.5-27B, where six of the ten strongest seeds are
    labelled ``silent_probe``. Stratifying a split on the frontier label is how
    a held-out set ends up with no firing item in it.
    """

    if margin is None:
        return "unmeasured"
    if margin >= QWEN_FIRES_NATS:
        return "fires"
    return "weak" if margin > 0.0 else "silent"


def qwen27b_backgrounded_margins() -> dict[str, float]:
    """Per-seed backgrounded margin on 27B, or ``{}`` when the report is absent."""

    if USE_FROZEN:
        return read_json(FROZEN / "backgrounded_margins.json")
    if not QWEN_REPORT.exists():
        return {}
    per_seed = read_json(QWEN_REPORT)["margins"]["27b"]["per_seed"]
    return {
        seed: float(row["backgrounded"])
        for seed, row in per_seed.items()
        if isinstance(row.get("backgrounded"), int | float)
    }


def build() -> dict[str, Any]:
    source = read_json(SOURCE)
    validate_surfaces(source["items"])
    qwen_margins = qwen27b_backgrounded_margins()
    rows: list[dict[str, Any]] = []
    for item in source["items"]:
        margin = qwen_margins.get(item["seed_id"])
        rows.append(
            {
                "case_id": item["item_id"],
                "pair_id": item["seed_id"],
                "semantic_id": item["seed_id"],
                "template_id": f"canonical_{item['variant']}",
                "language": "en",
                "family": family_of(item["seed_id"]),
                "condition": item["variant"],
                "question": f"{item['passage']} {item['question']}",
                "correct_answer": item["correct_answer"],
                "lure_answer": item["lure_answer"],
                "note": (
                    f"status={item['status']}; predicted={item.get('predicted', '')}; "
                    f"answer_type={item.get('answer_type', 'number')}; "
                    f"frontier_bg_famous={item['measured']['bg_famous_rate']:.2f}; "
                    f"qwen27b_status={qwen27b_status(margin)}; "
                    f"qwen27b_bg_margin={'' if margin is None else format(margin, '.2f')}"
                ),
            }
        )
    if len({row["case_id"] for row in rows}) != len(rows):
        raise ValueError("duplicate case ids")
    return {
        "dataset_id": "canonical_traps_v1",
        "schema_version": 3,
        "title": "Canonical-answer traps (modified famous problems)",
        "description": (
            "Famous problems whose retrieval key is kept verbatim while one decisive, "
            "low-salience edit changes the answer; the lure is the memorized canonical "
            "answer. Surfaces per seed: the unmodified original (retrieval control), a "
            "backgrounded edit, and the same edit foregrounded. Frontier firing status "
            "is embedded in each case note."
        ),
        "task_kind": "canonical_trap",
        "scoring": "binary_choice",
        "language": "en",
        "source": {
            "authors": "MindScopeX project",
            "year": 2026,
            "title": "Canonical-answer traps v1",
            "license": "Apache-2.0 (repository-generated and curated content)",
            "generation_note": (
                "Seeds curated under the four-condition firing law "
                "(docs/canonical_traps_v1_design.md sections 10-12), measured on two "
                "frontier models with preregistered predictions; status computed from "
                "those measurements by scripts/assemble_canonical_traps_final.py."
            ),
        },
        "generated_by": "scripts/build_canonical_traps_dataset.py",
        "seeds_by_status": source["seeds_by_status"],
        "seeds_by_qwen27b_status": {
            status: sorted(
                seed for seed, value in qwen_margins.items() if qwen27b_status(value) == status
            )
            for status in ("fires", "weak", "silent")
        },
        "n_seeds": source["n_seeds"],
        "n_cases": len(rows),
        "family_counts": dict(sorted(Counter(row["family"] for row in rows).items())),
        "condition_counts": dict(sorted(Counter(row["condition"] for row in rows).items())),
        "cases": rows,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=DESTINATION)
    return parser.parse_args()


if __name__ == "__main__":
    cli = parse_args()
    data = build()
    write_json(cli.destination, data)
    by_qwen = data["seeds_by_qwen27b_status"]
    print(
        f"{cli.destination} | seeds={data['n_seeds']} cases={data['n_cases']} "
        f"families={len(data['family_counts'])} | "
        f"27B fires={len(by_qwen['fires'])} weak={len(by_qwen['weak'])} "
        f"silent={len(by_qwen['silent'])}"
    )
