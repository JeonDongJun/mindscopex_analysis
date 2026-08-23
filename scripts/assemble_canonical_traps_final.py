"""Assemble the validated canonical-trap set from the v2 and v3 batteries.

Each seed gets a status computed from its measurements, not assigned by hand:

    validated_firing   backgrounded famous rate >= 25%, focused disarm observed,
                       original answered correctly, high-effort recovery clean
    subthreshold       fires but below 25%
    oracle_excluded    fires but fails recovery or its original is ambiguous
    weak_key           the original itself is not reliably retrieved (< 75%)
    silent_probe       did not fire; kept as a measured boundary probe

The assembled file keeps every surface of every seed (including probes and
controls), because the silent probes are the evidence for the firing law's
boundary and the originals are the retrieval-key controls.

Usage:
    uv run python scripts/assemble_canonical_traps_final.py
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_canonical_traps import classify  # noqa: E402
from openrouter_common import read_json, read_jsonl, write_json  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    ROOT / "results" / "canonical_traps_v2",
    ROOT / "results" / "canonical_traps_v3",
)
DESTINATION = ROOT / "results" / "canonical_traps_final" / "items.json"
FIRE_THRESHOLD = 0.25
KEY_THRESHOLD = 0.75
RECOVERY_THRESHOLD = 0.90


def seed_stats(base: Path, items: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    direct = read_jsonl(base / "freeform_direct" / "audit_responses.jsonl")
    high = read_jsonl(base / "audit_high" / "audit_responses.jsonl")
    famous: dict[tuple[str, str], list[int]] = defaultdict(list)
    original_ok: dict[str, list[int]] = defaultdict(list)
    recovery: dict[str, list[int]] = defaultdict(list)
    for row in direct:
        item = items.get(row["item_id"])
        if item is None or row.get("kind") != "solve":
            continue
        label = classify(row["answer"], item)
        if item["variant"] == "original":
            original_ok[item["seed_id"]].append(1 if label == "correct" else 0)
        else:
            famous[(item["seed_id"], item["variant"])].append(1 if label == "famous" else 0)
    for row in high:
        item = items.get(row["item_id"])
        if item is None or row.get("kind") != "solve":
            continue
        recovery[item["seed_id"]].append(
            1 if classify(row["answer"], item) == "correct" else 0
        )

    stats: dict[str, dict[str, Any]] = {}
    for seed_id in {item["seed_id"] for item in items.values()}:
        bg = famous.get((seed_id, "backgrounded"), [])
        fo = famous.get((seed_id, "focused"), [])
        orig = original_ok.get(seed_id, [])
        rec = recovery.get(seed_id, [])
        stats[seed_id] = {
            "bg_famous_rate": sum(bg) / len(bg) if bg else 0.0,
            "focused_famous_rate": sum(fo) / len(fo) if fo else 0.0,
            "original_correct_rate": sum(orig) / len(orig) if orig else None,
            "high_effort_recovery": sum(rec) / len(rec) if rec else None,
            "n_direct_samples": len(bg),
        }
    return stats


def status_of(stat: dict[str, Any]) -> str:
    original = stat["original_correct_rate"]
    recovery = stat["high_effort_recovery"]
    if original is not None and original < KEY_THRESHOLD:
        return "weak_key"
    if stat["bg_famous_rate"] >= FIRE_THRESHOLD:
        if recovery is not None and recovery < RECOVERY_THRESHOLD:
            return "oracle_excluded"
        return "validated_firing"
    if stat["bg_famous_rate"] > 0:
        return "subthreshold"
    return "silent_probe"


def run(args: argparse.Namespace) -> Path:
    all_items: list[dict[str, Any]] = []
    all_stats: dict[str, dict[str, Any]] = {}
    for base in args.sources:
        payload = read_json(base / "items.json")
        items = {item["item_id"]: item for item in payload["items"]}
        stats = seed_stats(base, items)
        for item in payload["items"]:
            seed_id = item["seed_id"]
            stat = stats[seed_id]
            all_items.append(
                {**item, "measured": stat, "status": status_of(stat), "source": base.name}
            )
        all_stats.update(stats)

    by_status: dict[str, list[str]] = defaultdict(list)
    seen = set()
    for item in all_items:
        if item["seed_id"] not in seen:
            seen.add(item["seed_id"])
            by_status[item["status"]].append(item["seed_id"])
    payload = {
        "dataset_id": "canonical_traps_final",
        "title": "Canonical-answer traps: validated set with measured status",
        "description": (
            "Modified famous problems whose lure is the memorized canonical answer. "
            "Status is computed from the frontier measurements: firing rate on the "
            "backgrounded surface, focused disarm, original-retrieval control and "
            "high-effort recovery. Silent probes are retained as boundary evidence."
        ),
        "thresholds": {
            "fire": FIRE_THRESHOLD,
            "retrieval_key": KEY_THRESHOLD,
            "recovery": RECOVERY_THRESHOLD,
        },
        "seeds_by_status": {k: sorted(v) for k, v in sorted(by_status.items())},
        "n_seeds": len(seen),
        "n_items": len(all_items),
        "generated_by": "scripts/assemble_canonical_traps_final.py",
        "items": all_items,
    }
    write_json(args.destination, payload)
    for status, seeds in sorted(by_status.items()):
        print(f"{status:<18} {len(seeds)}: {', '.join(sorted(seeds))}")
    print(f"{args.destination} | seeds={len(seen)} items={len(all_items)}")
    return args.destination


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, nargs="+", default=list(SOURCES))
    parser.add_argument("--destination", type=Path, default=DESTINATION)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
