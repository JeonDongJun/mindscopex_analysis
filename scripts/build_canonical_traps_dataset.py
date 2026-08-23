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
DESTINATION = ROOT / "src" / "mindscopex_analysis" / "data" / "canonical_traps_v1.json"


def family_of(seed_id: str) -> str:
    return seed_id.split("_")[0]


def build() -> dict[str, Any]:
    source = read_json(SOURCE)
    rows: list[dict[str, Any]] = []
    for item in source["items"]:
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
                    f"frontier_bg_famous={item['measured']['bg_famous_rate']:.2f}"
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
    print(
        f"{cli.destination} | seeds={data['n_seeds']} cases={data['n_cases']} "
        f"families={len(data['family_counts'])}"
    )
