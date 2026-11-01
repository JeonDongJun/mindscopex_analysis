"""Factorial-cue follow-up with immutable native-v2 physical interventions.

The versioned adapter preserves every native generation, identity, weight and
physical-edit check. Only the cohort, fit-pair curriculum and cross-world pool
support change. Dense directions remain explicitly distinct from SAE features.
"""

from __future__ import annotations

import hashlib
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
FROZEN = ROOT / "experiments/jobs/lure_mechanism_search_v2_20261024.py"
FROZEN_SHA256 = "da21199605d8857d7a2e6a4c3a19ecc6e1a7b72b33ec7d4c4071eaff5fd2d70c"
JOB = "lure_mechanism_factorial_v3_20261031"


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError("Exact_frozen_v2_adaptation_point_required")
    return source.replace(old, new)


def load_private_worker():
    raw = FROZEN.read_bytes()
    if hashlib.sha256(raw).hexdigest() != FROZEN_SHA256:
        raise ValueError("Frozen_native_v2_worker_changed")
    source = raw.decode("utf-8")
    source = replace_once(source, 'JOB = "lure_mechanism_search_v2_20261024"', f'JOB = "{JOB}"')
    source = source.replace(
        "scripts/prepare_weekend_mechanism_dataset_20261024.py",
        "scripts/prepare_factorial_mechanism_dataset_20261031.py",
    )
    source = replace_once(
        source,
        "        pairs = behavior_pairs(\n"
        '            self.cases, self.baselines, limit=self.probe.get("max_diagnostic_pairs", 6)\n'
        "        )\n        if not pairs:",
        "        fit_pairs = behavior_pairs(\n"
        '            self.cases, self.baselines, limit=self.probe.get("max_fit_pairs", 81)\n'
        "        )\n"
        '        pairs = fit_pairs[:self.probe.get("max_diagnostic_pairs", 6)]\n'
        "        if not pairs:",
    )
    source = replace_once(
        source,
        '        pairs = [p for p in pairs if p["trap"] in informative_ids]',
        "        pairs = [p for p in fit_pairs if self.informative_fit_pair(p, layer, region)]\n"
        '        self.diagnostics["feature_fit_behavior_pairs"] = [\n'
        '            {**p, "trap_id": p["trap"], "clean_id": p["clean"]} for p in pairs\n'
        "        ]\n"
        '        self.diagnostics["feature_fit_pair_count"] = len(pairs)\n'
        '        if len({p["world_id"] for p in pairs}) < 2:\n'
        "            pairs = []",
    )
    module = types.ModuleType("_factorial_native_v2_private")
    module.__file__ = __file__
    exec(compile(source, str(FROZEN), "exec"), module.__dict__)
    return module


private = load_private_worker()
_original_mechanism_screen_score = private.mechanism_screen_score


def behavior_pairs(cases, baselines, limit=81):
    """Only actual cue-conflict/lure-error versus neutral-clean/correct pairs."""
    private.require(type(limit) is int and 1 <= limit <= 81, "At_most_81_feature_fit_pairs")
    lookup = {c["case_id"]: c for c in cases}
    available = [
        p
        for p in private.structural_pairs(cases)
        if lookup[p["trap"]].get("factorial_cue_relation") == "conflict"
        and baselines[p["trap"]].get("answer_label") == "lure"
        and baselines[p["trap"]].get("valid_complete_answer") is True
        and private.science.correct(baselines[p["clean"]])
    ]
    families, golds, worlds, selected = {}, {}, {}, []
    while available and len(selected) < limit:

        def balance(pair):
            row = lookup[pair["trap"]]
            world = row.get("world_id", pair["pair_id"])
            return (
                families.get(pair["family"], 0),
                worlds.get(world, 0),
                golds.get(row["correct_answer"], 0),
                pair["family"],
                row["correct_answer"],
                pair["pair_id"],
            )

        pair = min(available, key=balance)
        available.remove(pair)
        row = lookup[pair["trap"]]
        world = row.get("world_id", pair["pair_id"])
        pair = {**pair, "world_id": world}
        selected.append(pair)
        families[pair["family"]] = families.get(pair["family"], 0) + 1
        golds[row["correct_answer"]] = golds.get(row["correct_answer"], 0) + 1
        worlds[world] = worlds.get(world, 0) + 1
    return selected


def informative_fit_pair(self, pair, layer, region):
    trap, clean = pair["trap"], pair["clean"]
    if region not in self.captures[trap][layer] or region not in self.captures[clean][layer]:
        return False
    trap_prefix = self.baselines[trap]["prompt_token_ids"][: self.positions[trap][region] + 1]
    clean_prefix = self.baselines[clean]["prompt_token_ids"][: self.positions[clean][region] + 1]
    return trap_prefix != clean_prefix and not private.torch.equal(
        self.captures[trap][layer][region], self.captures[clean][layer][region]
    )


def signed_feature_pool(sae, pairs, states, layer, region, limit=24):
    """Positive geometric alignment must recur in at least two distinct worlds."""
    torch = private.torch
    private.require(1 <= limit <= 64, "Bounded_candidate_feature_pool_required")
    scores = torch.zeros(sae.W_enc.shape[0], device=sae.W_enc.device)
    pair_support = torch.zeros_like(scores)
    world_masks = {}
    for pair in pairs:
        h, clean = states[pair["trap"]][layer][region], states[pair["clean"]][layer][region]
        z, _ = private.sparse_encoding(sae, h)
        delta = (h.float() - clean.float()).to(sae.W_dec.device)
        alignment = z * (sae.W_dec.float().T @ delta)
        scores += alignment / max(float(delta.norm()), 1e-12)
        mask = alignment > 0
        pair_support += mask
        world = pair.get("world_id", pair["pair_id"])
        world_masks[world] = world_masks.get(world, torch.zeros_like(mask)) | mask
    if not pairs:
        return []
    scores /= len(pairs)
    world_support = torch.stack(list(world_masks.values())).sum(0)
    allowed = torch.where((scores > 0) & (world_support >= 2))[0]
    order = allowed[torch.argsort(scores[allowed], descending=True, stable=True)][:limit]
    return [
        {
            "feature_id": int(i),
            "score": float(scores[i]),
            "positive_pair_support": int(pair_support[i]),
            "positive_world_support": int(world_support[i]),
            "minimum_positive_world_support": 2,
        }
        for i in order.tolist()
    ]


def mechanism_screen_score(candidate, measured, baselines):
    score = _original_mechanism_screen_score(candidate, measured, baselines)
    true_lure = sum(
        r.get("condition") == "trap"
        and baselines[r["case_id"]].get("factorial_cue_relation") == "conflict"
        and baselines[r["case_id"]].get("answer_label") == "lure"
        and baselines[r["case_id"]].get("valid_complete_answer") is True
        and private.science.correct(r)
        for r in measured
    )
    trap_repairs = sum(
        r.get("condition") == "trap"
        and baselines[r["case_id"]].get("factorial_cue_relation") == "conflict"
        and not private.science.correct(baselines[r["case_id"]])
        and private.science.correct(r)
        for r in measured
    )
    score.update(
        DISC_raw_net_gain=score["DISC_repairs"] - score["DISC_harms"],
        DISC_net_gain=true_lure - score["DISC_harms"],
        DISC_designated_lure_repairs=true_lure,
        DISC_trap_repairs=trap_repairs,
        DISC_OTHER_repairs=trap_repairs - true_lure,
        eligible=true_lure > score["DISC_harms"] and score["DISC_clean_harms"] == 0,
    )
    return score


def choose_screened_policy(screening):
    eligible = [r for r in screening if r["eligible"]]
    return (
        min(
            eligible,
            key=lambda r: (
                -r["DISC_designated_lure_repairs"],
                -r["DISC_net_gain"],
                r["DISC_harms"],
                -r["contrast_score"],
                r["candidate_id"],
            ),
        )
        if eligible
        else None
    )


private.behavior_pairs = behavior_pairs
private.signed_feature_pool = signed_feature_pool
private.mechanism_screen_score = mechanism_screen_score
private.choose_screened_policy = choose_screened_policy
private.MechanismSearch.informative_fit_pair = informative_fit_pair

# Export the unchanged public worker interface, retaining its private globals.
for _key, _value in vars(private).copy().items():
    if not _key.startswith("_") and _key not in {"ROOT", "JOB"}:
        globals()[_key] = _value


if __name__ == "__main__":
    private.main()
