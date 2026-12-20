"""Screen donor-specific SAE changes at the native work-rate answer boundary."""

from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
from pathlib import Path

from qwen9b_tsp_thinking_20261122 import (
    SAE_REPO,
    SAE_REVISION,
    Journal,
    matching_norm,
    read,
    save,
    sha,
)
from qwen9b_tsp_workrate_cached_anchor_20261122 import HEADER_IDS, CachedAnchorRunner

COHORT_SHA = "4cd6629b58806f4c4207255f40f3976e1531a39ebb9283ad849fba5e4199d769"
LAYER = 23
COUNTS = (4, 16, 64)


class Features:
    def __init__(self, torch, out):
        from huggingface_hub import hf_hub_download

        from mindscopex_analysis.qwen_scope import QwenScopeSAE
        from mindscopex_analysis.qwen_scope_official import qwen_scope_official_sparse_activations

        file = hf_hub_download(SAE_REPO, f"layer{LAYER}.sae.pt", revision=SAE_REVISION)
        weights = torch.load(file, map_location="cpu", weights_only=True)
        self.sae = QwenScopeSAE(
            SAE_REPO,
            LAYER,
            weights["W_enc"],
            weights["W_dec"],
            weights["b_enc"],
            weights["b_dec"],
            top_k=100,
        ).to(dtype=torch.float32)
        self.torch = torch
        self.encode = qwen_scope_official_sparse_activations
        self.decoder = self.sae.W_dec
        if self.decoder.shape == (self.sae.d_sae, self.sae.d_model):
            self.decoder = self.decoder.T
        if self.decoder.shape != (self.sae.d_model, self.sae.d_sae):
            raise ValueError("Unexpected QwenScope decoder dimensions")
        save(
            out / "sae.json",
            {"repo": SAE_REPO, "revision": SAE_REVISION, "sha256": sha(file), "k": 100},
        )

    def z(self, h):
        return self.encode(h, self.sae)[0]

    def vector(self, coeff):
        ids = coeff.nonzero().flatten()
        return self.decoder[:, ids] @ coeff[ids]

    def delivery(self, h, vector, ids, target):
        torch = self.torch
        edited = (h + vector).to(torch.bfloat16).float()
        post = self.z(edited)
        pre = self.z(h)
        change = (post - pre)[ids]
        ratio = float(change.dot(target) / target.square().sum()) if target.any() else None
        return {
            "delivery_ratio": ratio,
            "target_changed": int(torch.count_nonzero(change)),
            "target_count": int(torch.count_nonzero(target)),
        }

    def calibrate(self, h, ids, target, vector):
        """Ridge-fit the requested active coefficients in the local encoder."""
        torch = self.torch
        z = self.z(h)
        active = z[ids] > 0
        if not active.any():
            return None
        protected = torch.topk(z.masked_fill(torch.isin(torch.arange(len(z)), ids), -1), 16).indices
        selected = self.decoder[:, ids]
        fit = self.sae.W_enc[ids[active]] @ selected
        keep = self.sae.W_enc[protected] @ selected
        gram = fit.T @ fit + 0.25 * keep.T @ keep + 0.1 * (selected.T @ selected)
        gram.diagonal().add_(1e-4)
        result = selected @ torch.linalg.solve(gram, fit.T @ target[active])
        if result.norm() > vector.norm() and result.norm() > 0:
            return matching_norm(result, float(vector.norm()))
        return result


def gradient(runner, case):
    """Use full-answer log probabilities for ranking, with teacher-forced development passes."""
    torch = runner.torch
    prompt = runner.prompt(case, False) + HEADER_IDS
    pos = len(prompt) - 1
    values = []
    for name in ("gold", "lure"):
        canonical = runner.answer_ids(case, name)
        if canonical[: len(HEADER_IDS)] != HEADER_IDS:
            raise ValueError("Unexpected canonical answer header")
        ids = canonical[len(HEADER_IDS) :]
        trace = {}

        def leaf(_module, _args, output):
            h = output if torch.is_tensor(output) else output[0]
            trace["leaf"] = h[:, pos, :].detach().float().requires_grad_(True)
            edit = h.clone()
            edit[:, pos, :] = trace["leaf"].to(h.dtype)
            return edit if torch.is_tensor(output) else (edit, *output[1:])

        hook = runner.blocks[LAYER].register_forward_hook(leaf)
        try:
            x = runner.tensor(prompt + ids[:-1])
            with torch.enable_grad():
                output = runner.model(
                    input_ids=x,
                    attention_mask=torch.ones_like(x),
                    use_cache=False,
                    logits_to_keep=len(ids),
                )
                logits = output.logits[0].float().log_softmax(dim=-1)
                score = logits.gather(1, runner.tensor(ids).T).sum()
                g = torch.autograd.grad(score, trace["leaf"])[0][0].detach().cpu()
                if not torch.isfinite(g).all():
                    raise RuntimeError("Nonfinite answer gradient")
                values.append(g)
        finally:
            hook.remove()
    return values[0] - values[1]


def states(runner, world):
    t = world["roles"]["trap"]
    c = world["roles"]["control"]
    t_answer = runner.capture_answer(t, [LAYER])[LAYER]
    c_answer = runner.capture_answer(c, [LAYER])[LAYER]
    t_off, t_on = (runner.capture(runner.prompt(t, mode), [LAYER])[LAYER] for mode in (False, True))
    return {"trap": t_answer, "control": c_answer, "off_start": t_off, "on_start": t_on}


def rank(runner, features, worlds, out):
    torch = runner.torch
    scores = {"c": torch.zeros(features.sae.d_sae), "on": torch.zeros(features.sae.d_sae)}
    progress = Journal(out / "development.jsonl")
    for world in worlds:
        h = states(runner, world)
        z = {k: features.z(v) for k, v in h.items()}
        sensitivity = features.decoder.T @ gradient(runner, world["roles"]["trap"])
        scores["c"] += (z["control"] - z["trap"]) * sensitivity
        scores["on"] += (z["on_start"] - z["off_start"]) * sensitivity
        progress.run(world["world_id"], lambda: {"world_id": world["world_id"]})
    masks = {}
    for key, score in scores.items():
        ids = torch.argsort(score, descending=True, stable=True)
        masks[key] = ids[score[ids] > 0][: max(COUNTS)]
        if not len(masks[key]):
            raise RuntimeError(f"No positive development features for {key}")
    save(out / "frozen_masks.json", {k: v.tolist() for k, v in masks.items()})
    return masks


def cross_donor(world, candidates):
    def numbers(w):
        spec = w["roles"]["trap"]["answer_spec"]
        return Fraction(spec["gold"]), Fraction(spec["lure"])

    gold, lure = numbers(world)
    usable = [w for w in candidates if numbers(w)[0] not in (gold, lure)]
    return min(
        usable,
        key=lambda w: (
            numbers(w)[1] / numbers(w)[0] != lure / gold,
            w["context_group"] != world["context_group"],
            w["world_id"],
        ),
    )


def patch_arms(features, src, dst, mask, seed):
    torch = features.torch
    coeff = features.z(src) - features.z(dst)
    dense = src - dst
    devector = features.vector(coeff)
    arms = {
        "whole_residual": (dense, None),
        "all_sae": (devector, None),
        "error_only": (dense - devector, None),
    }
    pool = coeff.nonzero().flatten()
    rng = torch.Generator().manual_seed(seed)
    for n in COUNTS:
        ids = mask[:n]
        active = ids[coeff[ids] != 0]
        target = coeff[active]
        direction = features.decoder[:, active] @ target
        arms[f"selected_{n}"] = (direction, (active, target))
        random_ids = pool[~torch.isin(pool, active)]
        random_ids = random_ids[torch.randperm(len(random_ids), generator=rng)[: len(active)]]
        random_target = coeff[random_ids]
        random_vector = features.decoder[:, random_ids] @ random_target
        if len(random_ids) == len(active) and (random_vector.norm() > 0 or direction.norm() == 0):
            random_vector = matching_norm(random_vector, float(direction.norm()))
            arms[f"random_{n}"] = (random_vector, None)
    return arms


def evaluate(runner, features, worlds, masks, out):
    baseline = Journal(out / "baseline.jsonl")
    heldout = Journal(out / "trap_patches.jsonl")
    guards = Journal(out / "guard_patches.jsonl")
    cache = {}
    for world in worlds:
        wid = world["world_id"]
        for role, case in world["roles"].items():

            def base_row():
                response, captures = runner._at_anchor(case, capture=[LAYER])
                expected = case["reference_off"]["generated_ids"]
                return {
                    "world_id": wid,
                    "role": role,
                    "reference_matches": response["final_ids"] == expected,
                    "anchor": captures[LAYER].tolist(),
                    **response,
                }

            row = baseline.run(f"{wid}/{role}", base_row)
            if not row["reference_matches"]:
                raise RuntimeError(f"Native OFF reference changed: {case['case_id']}")
            cache[wid, role] = runner.torch.tensor(row["anchor"], dtype=runner.torch.float32)

    for i, world in enumerate(worlds):
        wid = world["world_id"]
        t = world["roles"]["trap"]
        receiver = cache[wid, "trap"]
        other = cross_donor(world, worlds)
        other_id = other["world_id"]
        other_gold = Fraction(other["roles"]["control"]["answer_spec"]["gold"])
        off_start, on_start = (
            runner.capture(runner.prompt(t, mode), [LAYER])[LAYER] for mode in (False, True)
        )
        sources = (
            ("same_c", cache[wid, "control"], receiver, masks["c"]),
            ("different_c", cache[other_id, "control"], receiver, masks["c"]),
            ("early_on", on_start, off_start, masks["on"]),
        )
        for j, (source, src, dst, mask) in enumerate(sources):
            arms = patch_arms(features, src, dst, mask, 20261128 + 3 * i + j)
            for arm, (direction, intended) in arms.items():

                def patch_row(kind, vector):
                    response = runner.generate_at_anchor(t, LAYER, vector)
                    diagnostics = features.delivery(receiver, vector, *intended) if intended else {}
                    label = response["grade"]["normalized"]
                    follows_donor = (
                        source == "different_c"
                        and label is not None
                        and Fraction(label) == other_gold
                    )
                    return {
                        "world_id": wid,
                        "source": source,
                        "arm": kind,
                        "different_donor_id": other_id if source == "different_c" else None,
                        "different_donor_gold": str(other_gold)
                        if source == "different_c"
                        else None,
                        "follows_donor": follows_donor,
                        **diagnostics,
                        **response,
                    }

                row = heldout.run(f"{wid}/{source}/{arm}", lambda: patch_row(arm, direction))
                if (
                    arm == "selected_16"
                    and row.get("delivery_ratio") is not None
                    and row["delivery_ratio"] < 0.5
                ):
                    adjusted = features.calibrate(receiver, *intended, direction)
                    if adjusted is not None:
                        heldout.run(
                            f"{wid}/{source}/calibrated_16",
                            lambda: patch_row("calibrated_16", adjusted),
                        )
                if arm == "selected_16" or (source == "same_c" and arm == "whole_residual"):
                    for role in ("control", "counterfactual", "paraphrase"):
                        case = world["roles"][role]
                        base_outcome = baseline.rows[f"{wid}/{role}"]["outcome"]
                        guards.run(
                            f"{wid}/{role}/{source}/{arm}",
                            lambda: {
                                "world_id": wid,
                                "role": role,
                                "source": source,
                                "arm": arm,
                                "baseline_outcome": base_outcome,
                                **runner.generate_at_anchor(case, LAYER, direction),
                            },
                        )

    def group(rows, field):
        return dict(Counter(f"{r['source']}/{r['arm']}/{r[field]}" for r in rows))

    save(
        out / "final.json",
        {
            "status": "complete",
            "baseline": len(baseline.rows),
            "trap_patches": len(heldout.rows),
            "guard_patches": len(guards.rows),
            "outcomes": group(heldout.rows.values(), "outcome"),
            "guard_losses": group(
                [
                    r
                    for r in guards.rows.values()
                    if r["baseline_outcome"] == "correct" and r["outcome"] != "correct"
                ],
                "role",
            ),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--through", choices=("behavior", "raw", "sae"), default="sae")
    args = parser.parse_args()
    if sha(args.cohort) != COHORT_SHA:
        raise ValueError("Unexpected frozen cohort")
    cohort = read(args.cohort)
    args.out.mkdir(parents=True, exist_ok=True)
    save(
        args.out / "job.json",
        {
            "cohort_sha256": COHORT_SHA,
            "worker": sha(Path(__file__)),
            "layer": LAYER,
            "feature_counts": COUNTS,
        },
    )
    runner = CachedAnchorRunner(cohort, args.out)
    runner.torch.set_num_threads(4)
    features = Features(runner.torch, args.out)
    masks = rank(runner, features, cohort["development"], args.out)
    evaluate(runner, features, cohort["evaluation"], masks, args.out)


if __name__ == "__main__":
    main()
