"""Compare pre-reasoning donors and frozen steering at the numeric answer boundary."""

from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

from ct_or_clear_v03_qwen_native_20261115 import grade
from qwen9b_answer_only_grammar import HEADER, accepts
from qwen9b_tsp_answer_only_20261122 import DirectRunner, effects
from qwen9b_tsp_thinking_20261122 import (
    COHORT_SHA,
    FINAL_CAP,
    Journal,
    matching_norm,
    read,
    save,
    sha,
)

VECTOR_PATH = Path("experiments/assets/qwen9b_tsp_workrate_anchor_20261122/joint_L19.npy")
VECTOR_SHA = "9087e872c816cf8ca98174ebb0c311bcda33e57f567d3db1e5871b7ea134c58c"
HEADER_IDS = [95429, 25, 220]
LAYERS = (19, 23)
DOSES = (0.5, 1.0)


class AnchorRunner(DirectRunner):
    def anchor(self, case):
        return self.prompt(case, False) + HEADER_IDS

    def capture_answer(self, case, layers):
        return self.capture(self.anchor(case), layers)

    def generate_at_anchor(self, case, layer=None, delta=None, *, donor=None):
        from transformers import LogitsProcessorList

        start = time.monotonic()
        torch = self.torch
        prompt = self.anchor(case)
        receipt = {}

        def mask(input_ids, scores):
            state = self.grammar.state("number", HEADER_IDS + input_ids[0, len(prompt) :].tolist())
            allowed = self.allowed("number", state)
            masked = torch.full_like(scores, -torch.inf)
            masked[:, allowed] = scores[:, allowed]
            return masked

        x = self.tensor(prompt)
        with self.edit(prompt, layer, delta, receipt, replacement=donor), torch.inference_mode():
            output = self.model.generate(
                input_ids=x,
                attention_mask=torch.ones_like(x),
                do_sample=False,
                num_beams=1,
                max_new_tokens=FINAL_CAP - len(HEADER_IDS),
                use_cache=True,
                eos_token_id=self.eos,
                pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id,
                logits_processor=LogitsProcessorList([mask]),
            )
        ids = HEADER_IDS + output[0, len(prompt) :].tolist()
        terminated = ids[-1] in self.eos
        text = self.tok.decode(
            ids[:-1] if terminated else ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        if terminated and (
            not accepts("number", text) or self.grammar.state("number", ids) != "eos"
        ):
            raise RuntimeError("Completed output violates answer grammar")
        return {
            "case_id": case["case_id"],
            "final_ids": ids,
            "response": text,
            "terminated": terminated,
            "outcome": grade(case["answer_spec"], text, not terminated)["outcome"],
            "elapsed_seconds": time.monotonic() - start,
            **receipt,
        }

    def margin(self, case, layer=None, delta=None, *, donor=None):
        prompt = self.anchor(case)
        scores = {}
        for name in ("gold", "lure"):
            ids = self.answer_ids(case, name)
            if ids[: len(HEADER_IDS)] != HEADER_IDS:
                raise RuntimeError("Canonical answer has a different header")
            answer = ids[len(HEADER_IDS) :]
            with self.edit(prompt, layer, delta, {}, replacement=donor):
                logits = self.logit(prompt + answer[:-1], count=len(answer))
            state = "start"
            terms = []
            for row, token in zip(logits, answer, strict=True):
                terms.append(
                    row[token] - self.torch.logsumexp(row[self.allowed("number", state)], 0)
                )
                state = self.grammar.transitions("number", state)[token]
            scores[name] = float(self.torch.stack(terms).sum())
        return scores["gold"] - scores["lure"]


def compare_donors(runner, worlds, base, out):
    torch = runner.torch
    journal = Journal(out / "raw.jsonl")
    anchor_scores = Journal(out / "anchor_scores.jsonl")
    for world in worlds:
        wid, roles = world["world_id"], world["roles"]
        control, trap = roles["control"], roles["trap"]
        if (base[wid, "control"]["outcome"], base[wid, "trap"]["outcome"]) != ("correct", "lure"):
            continue
        base_margin = anchor_scores.run(wid, lambda: {"margin": runner.margin(trap)})["margin"]
        c_answer, t_answer = (runner.capture_answer(case, LAYERS) for case in (control, trap))
        c_off, c_on, t_off, t_on = (
            runner.capture(runner.prompt(case, on), LAYERS)
            for case in (control, trap)
            for on in (False, True)
        )
        for layer in LAYERS:
            clean = c_answer[layer] - t_answer[layer]
            early = t_on[layer] - t_off[layer]
            adjusted = early - (c_on[layer] - c_off[layer])
            rng = torch.Generator().manual_seed(20261122 + layer)
            random = torch.randn(clean.shape, generator=rng)
            for dose in DOSES:
                target_norm = dose * float(clean.norm())
                moves = {
                    "clean_answer": dose * clean,
                    "early_on": matching_norm(early, target_norm),
                    "early_control_subtracted": matching_norm(adjusted, target_norm),
                    "random": matching_norm(random, target_norm),
                }
                for name, delta in moves.items():
                    donor = c_answer[layer] if name == "clean_answer" and dose == 1 else None
                    edit = delta if donor is None else None

                    def produce():
                        generated = runner.generate_at_anchor(trap, layer, edit, donor=donor)
                        margin = generated.get("first_token_margin")
                        if margin is None:
                            margin = runner.margin(trap, layer, edit, donor=donor)
                        if donor is not None and not generated["exact_donor"]:
                            raise RuntimeError("Exact C residual replacement failed")
                        return {
                            "world_id": wid,
                            "context": world["context_group"],
                            "layer": layer,
                            "dose": dose,
                            "condition": name,
                            "clean_norm": float(clean.norm()),
                            "early_norm": float(early.norm()),
                            "early_control_subtracted_norm": float(adjusted.norm()),
                            "requested_norm": float(delta.norm()),
                            "margin": margin,
                            "margin_delta": margin - base_margin,
                            **generated,
                        }

                    journal.run(f"{wid}/{layer}/{dose}/{name}", produce)
    return journal.rows.values()


def transfer_frozen(runner, worlds, base, out):
    import numpy as np

    torch = runner.torch
    frozen = torch.from_numpy(np.load(VECTOR_PATH, allow_pickle=False)).float()
    if frozen.shape != (4096,) or not torch.isfinite(frozen).all():
        raise ValueError("Invalid frozen L19 vector")
    vectors = {"joint_L19": frozen, "reverse": -frozen, "zero": torch.zeros_like(frozen)}
    for seed in (17, 29, 43):
        rng = torch.Generator().manual_seed(seed)
        vectors[f"random_{seed}"] = matching_norm(
            torch.randn(frozen.shape, generator=rng), float(frozen.norm())
        )
    journal = Journal(out / "fixed.jsonl")
    for w in worlds:
        wid = w["world_id"]
        strict = (base[wid, "control"]["outcome"], base[wid, "trap"]["outcome"]) == (
            "correct",
            "lure",
        )
        for role, case in w["roles"].items():
            b = base[wid, role]
            for name, delta in vectors.items():

                def produce():
                    generated = runner.generate_at_anchor(case, 19, delta)
                    if name == "zero" and generated["final_ids"] != b["final_ids"]:
                        raise RuntimeError("Zero control changed output token IDs")
                    return {
                        "world_id": wid,
                        "context": w["context_group"],
                        "role": role,
                        "condition": name,
                        "base_outcome": b["outcome"],
                        "strict_tsp": strict,
                        **generated,
                    }

                journal.run(f"{wid}/{role}/{name}", produce)
    return journal.rows.values()


def main(runner_type=AnchorRunner, worker_path=Path(__file__)):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--through", choices=("behavior", "raw", "sae"), default="sae")
    args = parser.parse_args()
    if sha(args.cohort) != COHORT_SHA or sha(VECTOR_PATH) != VECTOR_SHA:
        raise ValueError("Frozen cohort or frozen vector hash mismatch")
    cohort = read(args.cohort)
    worlds = [w for w in cohort["worlds"] if w["family"] == "work_rate"]
    if len(worlds) != 10:
        raise ValueError("Expected all 10 work-rate cases from frozen TSP50")
    for w in worlds:
        for case in w["roles"].values():
            if case["reference_off"]["generated_ids"][: len(HEADER_IDS)] != HEADER_IDS:
                raise ValueError("Frozen reference does not naturally emit the chosen header")
    args.out.mkdir(parents=True, exist_ok=True)
    save(
        args.out / "job.json",
        {
            "world_ids": [w["world_id"] for w in worlds],
            "layers": LAYERS,
            "doses": DOSES,
            "vector_sha256": VECTOR_SHA,
            "cohort_sha256": COHORT_SHA,
            "worker_sha256": sha(worker_path),
            "receiver": runner_type.__name__,
            "anchor_ids": HEADER_IDS,
            "mode": "native_off_with_numeric_answer_grammar",
            "total_answer_cap": FINAL_CAP,
            "sae_generations": 0,
        },
    )
    runner = runner_type(cohort, args.out)
    if runner.tok.encode(HEADER, add_special_tokens=False) != HEADER_IDS:
        raise ValueError("Unexpected answer header tokenization")
    baseline = Journal(args.out / "baseline.jsonl")
    base = {}
    for w in worlds:
        for role, case in w["roles"].items():
            wid, ref = w["world_id"], case["reference_off"]
            for target in ("gold", "lure"):
                runner.grammar.verify("number", runner.answer_ids(case, target), runner.tok)

            def produce():
                generated = runner.generate_at_anchor(case)
                return {
                    "world_id": wid,
                    "role": role,
                    "same_as_reference": generated["final_ids"] == ref["generated_ids"],
                    "reference_outcome": ref["grade"]["outcome"],
                    **generated,
                }

            base[wid, role] = baseline.run(f"{wid}/{role}", produce)
    summary = {
        "baseline_rows": len(base),
        "baseline_identical_to_reference": sum(r["same_as_reference"] for r in base.values()),
        "baseline_outcomes": dict(Counter(f"{r['role']}/{r['outcome']}" for r in base.values())),
        "preserved_tsp": sum(
            (base[w["world_id"], "control"]["outcome"], base[w["world_id"], "trap"]["outcome"])
            == ("correct", "lure")
            for w in worlds
        ),
    }
    save(args.out / "behavior_summary.json", summary)
    if args.through != "behavior":
        rows = compare_donors(runner, worlds, base, args.out)
        summary["raw_rows"] = len(rows)
        summary["raw_outcomes"] = dict(
            Counter(f"{r['layer']}/{r['dose']}/{r['condition']}/{r['outcome']}" for r in rows)
        )
        summary["raw_noncompleted"] = sum(not r["terminated"] for r in rows)
    if args.through == "sae":
        fixed = transfer_frozen(runner, worlds, base, args.out)
        summary["fixed_rows"] = len(fixed)
        summary["fixed"] = effects(fixed)
    save(args.out / "final.json", {**summary, "status": "complete", "sae_generations": 0})


if __name__ == "__main__":
    main()
