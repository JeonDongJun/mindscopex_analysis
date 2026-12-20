"""Rank memes by whether authoring more edits for them can produce a useful item.

Two authoring rounds that followed the firing law produced 0 of 23 usable traps,
and a structural analysis then found that the law's edit features do not separate
firing from non-firing traps at all. The measured reason is a variance split: on
``canonical_traps_v1`` backgrounded margins, roughly three quarters of the
variance is *which meme it is* and only one quarter is *which edit was made*.
Authoring a new meme therefore gambles on the dominant term with no way to
predict it, which is what the 0/23 looks like from the inside.

What an author can actually move is the within-meme quarter. That is also what a
layer-wise readout such as J-lens needs: a pair of prompts built on the *same*
meme, with similar edit geometry, that land on opposite sides of the decision.
``canonical_traps_v1`` contains exactly one such pair (``lily``), which is why
this module exists -- to say where a second, third and fourth can come from.

A meme is a candidate when two measured quantities line up:

``edit_sensitivity``   how far its margin moves when the edit changes
``distance_to_boundary``  how far its margin currently sits from zero

If an edit can swing the margin further than the gap to zero, a discordant pair
is reachable; otherwise no amount of rewording will cross it. ``widgets`` is the
clear negative -- three different edit classes land within 0.5 nat of each other,
3.5 nat away from the boundary.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

Row = Mapping[str, Any]

#: ``edit_sensitivity`` is measured from the backgrounded/focused pair, which is
#: a *larger* rewrite than one alternative backgrounded edit would be, so the
#: swing it reports is optimistic. On the three families that also have several
#: backgrounded seeds the two agree closely (lily 11.9 vs 11.4, months 4.3 vs
#: 3.7, widgets 0.5 vs 0.4), so the proxy is kept but discounted.
DEFAULT_SENSITIVITY_DISCOUNT = 1.0

#: Reachability is a ratio of swing to gap. The cut at 1.0 is not precise enough
#: to separate 0.96 from 1.04, so a band below it is reported as borderline
#: rather than silently discarded.
DEFAULT_REACHABLE_RATIO = 1.0
BORDERLINE_RATIO = 0.7

#: Rungs closer than this in margin are not reliably distinguishable, so it sets
#: how many graded edits of one meme are worth authoring.
DEFAULT_RUNG_SPACING_NATS = 1.5


def family_profiles(
    rows: Iterable[Row],
    *,
    base_condition: str = "backgrounded",
    contrast_condition: str = "focused",
    margin_field: str = "choice_margin",
) -> list[dict[str, Any]]:
    """Per-meme firing margin, edit sensitivity and distance to the boundary.

    Rows are per case; a meme with several seeds contributes the seed whose
    margin is closest to zero, because that is the one an extra edit has the
    best chance of pushing across.
    """

    by_seed: dict[str, dict[str, Any]] = {}
    for row in rows:
        seed = str(row.get("pair_id") or "").strip()
        condition = str(row.get("condition") or "").strip()
        if not seed or condition not in (base_condition, contrast_condition):
            continue
        entry = by_seed.setdefault(seed, {"family": str(row.get("family") or "")})
        entry[condition] = float(row[margin_field])

    by_family: dict[str, list[dict[str, Any]]] = {}
    for seed, entry in by_seed.items():
        if base_condition not in entry or contrast_condition not in entry:
            continue
        base = entry[base_condition]
        by_family.setdefault(entry["family"], []).append(
            {
                "seed": seed,
                "base_margin": base,
                "contrast_margin": entry[contrast_condition],
                "edit_sensitivity": abs(base - entry[contrast_condition]),
                "distance_to_boundary": abs(base),
                "fires": base > 0.0,
            }
        )

    profiles: list[dict[str, Any]] = []
    for family, seeds in sorted(by_family.items()):
        closest = min(seeds, key=lambda s: s["distance_to_boundary"])
        fired = [s for s in seeds if s["fires"]]
        margins = [s["base_margin"] for s in seeds]
        profiles.append(
            {
                "family": family,
                "n_seeds": len(seeds),
                "closest_seed": closest["seed"],
                "base_margin": closest["base_margin"],
                "edit_sensitivity": closest["edit_sensitivity"],
                "distance_to_boundary": closest["distance_to_boundary"],
                "fires": closest["fires"],
                "n_fired_seeds": len(fired),
                "observed_span": max(margins) - min(margins) if len(margins) > 1 else None,
                "already_discordant": len({s["fires"] for s in seeds}) > 1,
                "seeds": seeds,
            }
        )
    return profiles


def rank_targets(
    profiles: Sequence[Row],
    *,
    sensitivity_discount: float = DEFAULT_SENSITIVITY_DISCOUNT,
    reachable_ratio: float = DEFAULT_REACHABLE_RATIO,
    rung_spacing: float = DEFAULT_RUNG_SPACING_NATS,
) -> list[dict[str, Any]]:
    """Order memes by how likely an extra edit is to produce a discordant pair.

    ``ladder_rungs`` is the stronger use of the same measurement: rather than one
    firing and one non-firing edit, a responsive meme can carry a graded series
    spanning the boundary, which gives a layer-wise readout a continuum instead
    of a binary contrast.
    """

    if not 0.0 < sensitivity_discount <= 1.0:
        raise ValueError("sensitivity_discount must be in (0, 1]")
    if reachable_ratio <= 0.0:
        raise ValueError("reachable_ratio must be positive")
    if rung_spacing <= 0.0:
        raise ValueError("rung_spacing must be positive")

    ranked: list[dict[str, Any]] = []
    for profile in profiles:
        gap = float(profile["distance_to_boundary"])
        swing = float(profile["edit_sensitivity"]) * sensitivity_discount
        ratio = float("inf") if gap == 0.0 else swing / gap
        if profile["already_discordant"]:
            tier, why = "have", "already has a firing and a non-firing edit"
        elif ratio >= reachable_ratio * 2.0:
            tier, why = "priority", "edits swing much further than the gap to the boundary"
        elif ratio >= reachable_ratio:
            tier, why = "reachable", "edits swing about as far as the gap to the boundary"
        elif ratio >= BORDERLINE_RATIO:
            tier, why = "borderline", "swing is close to the gap; the proxy cannot decide"
        else:
            tier, why = "unreachable", "edits move this meme less than the gap to the boundary"
        ranked.append(
            {
                **{k: v for k, v in profile.items() if k != "seeds"},
                "swing_to_gap": ratio,
                "ladder_rungs": int(swing // rung_spacing) + 1,
                "tier": tier,
                "reason": why,
            }
        )

    order = {"have": 0, "priority": 1, "reachable": 2, "borderline": 3, "unreachable": 4}
    ranked.sort(key=lambda row: (order[row["tier"]], -row["swing_to_gap"]))
    return ranked


def render_markdown(ranked: Sequence[Row]) -> str:
    """Render the authoring plan as a table an author can work straight from."""

    counts: dict[str, int] = {}
    for row in ranked:
        counts[row["tier"]] = counts.get(row["tier"], 0) + 1
    lines = [
        "# Expansion targets — where another edit can produce a discordant pair",
        "",
        "A discordant pair is two edits of one meme, one firing and one not. It holds "
        "the meme constant, which is where three quarters of the margin variance sits, "
        "and it is the matched input a layer-wise readout needs.",
        "",
        "| tier | memes |",
        "|---|---:|",
    ]
    for tier in ("have", "priority", "reachable", "borderline", "unreachable"):
        lines.append(f"| {tier} | {counts.get(tier, 0)} |")
    lines += [
        "",
        "| meme | seed | margin | edit swing | gap to 0 | swing/gap | rungs | tier |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in ranked:
        ratio = row["swing_to_gap"]
        lines.append(
            f"| {row['family']} | {row['closest_seed']} | {row['base_margin']:+.2f} "
            f"| {row['edit_sensitivity']:.2f} | {row['distance_to_boundary']:.2f} "
            f"| {'inf' if ratio == float('inf') else f'{ratio:.2f}'} "
            f"| {row['ladder_rungs']} | {row['tier']} |"
        )
    lines += [
        "",
        "`edit swing` comes from the backgrounded/focused pair, a larger rewrite than "
        "one alternative backgrounded edit, so reachability is optimistic and ranks "
        "rather than decides. Authoring should start at the top and stop when enough "
        "discordant pairs exist.",
    ]
    return "\n".join(lines) + "\n"
