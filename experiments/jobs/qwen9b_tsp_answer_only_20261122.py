"""Patch the same question's pre-reasoning residual while decoding an answer only."""

from __future__ import annotations

import argparse
import statistics
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from ct_or_clear_v03_qwen_native_20261115 import canonical, grade
from qwen9b_answer_only_grammar import AnswerGrammar, accepts
from qwen9b_tsp_thinking_20261122 import (
    COHORT_SHA,
    FINAL_CAP,
    ROLES,
    Journal,
    Runner,
    matching_norm,
    read,
    save,
    sha,
)

WORLD_IDS = (
    "ctclear03_reported_claim_g3_03",
    "ctclear03_rule_violation_search_g2_03",
    "ctclear03_sum_difference_g6_07",
    "ctclear03_work_rate_g3_02",
    "ctclear03_work_rate_g4_10",
    "ctclear03_reported_claim_g3_05",
)
LAYERS = (19, 23, 27, 29)
DOSES = (0.1, 0.25, 0.5, 1.0)


class DirectRunner(Runner):
    def __init__(self, cohort, out):
        super().__init__(cohort, out)
        self.grammar = AnswerGrammar(
            self.tok, self.eos, self.model.get_output_embeddings().weight.shape[0]
        )
        self._prompts = {}
        self._gpu_masks = {}

    def prompt(self, case, thinking):
        key = case["case_id"], thinking
        if key not in self._prompts:
            self._prompts[key] = super().prompt(case, thinking)
        return self._prompts[key]

    @contextmanager
    def edit(self, prompt, layer, direction, meta, *, replacement=None):
        if direction is None and replacement is None:
            yield
            return
        torch = self.torch
        changed = False
        move = direction.cuda().float() if direction is not None else None
        donor = replacement.cuda() if replacement is not None else None

        def apply(_module, _inputs, output):
            nonlocal changed
            if changed:
                return output
            h = output if torch.is_tensor(output) else output[0]
            pos = len(prompt) - 1
            if h.shape[1] < len(prompt):
                raise RuntimeError("Receiver prefill hook missed the prompt anchor")
            result = h.clone()
            proposed = donor if donor is not None else h[0, pos].float() + move
            result[0, pos] = proposed.to(h.dtype)
            edited = result[0, pos].float()
            meta["actual_norm"] = float((edited - h[0, pos].float()).norm())
            if donor is not None:
                meta["exact_donor"] = bool(torch.equal(edited, donor.float()))
            changed = True
            return result if torch.is_tensor(output) else (result, *output[1:])

        handle = self.blocks[layer].register_forward_hook(apply)
        try:
            yield
            if not changed:
                raise RuntimeError("Patch did not edit the receiver")
        finally:
            handle.remove()

    def tensor(self, ids):
        return self.torch.tensor([ids], device="cuda:0")

    def answer_ids(self, case, target):
        text = "FINAL: " + canonical(case["answer_spec"], target)
        return self.tok.encode(text, add_special_tokens=False) + [self.tok.eos_token_id]

    def answer_only(self, case, layer=None, direction=None):
        start = time.monotonic()
        from transformers import LogitsProcessorList

        torch = self.torch
        prompt = self.prompt(case, False)
        kind = case["answer_spec"]["kind"]
        direct = self
        metadata = {}

        class Mask:
            def __call__(self, input_ids, scores):
                history = input_ids[0, len(prompt) :].tolist()
                state = direct.grammar.state(kind, history)
                allowed = direct.allowed(kind, state)
                masked = torch.full_like(scores, -torch.inf)
                masked[:, allowed] = scores[:, allowed]
                return masked

        x = self.tensor(prompt)
        with self.edit(prompt, layer, direction, metadata), torch.inference_mode():
            output = self.model.generate(
                input_ids=x,
                attention_mask=torch.ones_like(x),
                do_sample=False,
                num_beams=1,
                max_new_tokens=FINAL_CAP,
                use_cache=True,
                eos_token_id=self.eos,
                pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id,
                logits_processor=LogitsProcessorList([Mask()]),
            )
        ids = output[0, len(prompt) :].tolist()
        ended = bool(ids and ids[-1] in self.eos)
        answer = ids[:-1] if ended else ids
        text = self.tok.decode(
            answer, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        if ended and (not accepts(kind, text) or self.grammar.state(kind, ids) != "eos"):
            raise RuntimeError("Completed output violates answer grammar")
        verdict = grade(case["answer_spec"], text, not ended)
        return {
            "case_id": case["case_id"],
            "final_ids": ids,
            "response": text,
            "outcome": verdict["outcome"],
            "grade": verdict,
            "terminated": ended,
            "elapsed_seconds": time.monotonic() - start,
            **metadata,
        }

    def allowed(self, kind, state):
        key = kind, state
        if key not in self._gpu_masks:
            legal = list(self.grammar.transitions(kind, state))
            self._gpu_masks[key] = self.torch.tensor(legal, dtype=self.torch.long, device="cuda:0")
        return self._gpu_masks[key]

    def logit(self, ids, *, count=1):
        x = self.tensor(ids)
        with self.torch.inference_mode():
            return (
                self.model(
                    input_ids=x,
                    attention_mask=self.torch.ones_like(x),
                    use_cache=True,
                    logits_to_keep=count,
                )
                .logits[0]
                .float()
            )

    def scores(self, case, layer=None, direction=None):
        torch = self.torch
        prompt = self.prompt(case, False)
        kind = case["answer_spec"]["kind"]
        scores = {}
        for name in ("gold", "lure"):
            answer = self.answer_ids(case, name)
            with self.edit(prompt, layer, direction, {}):
                logits = self.logit(prompt + answer[:-1], count=len(answer))
            state = 0
            terms = []
            for row, token in zip(logits, answer, strict=True):
                terms.append(row[token] - torch.logsumexp(row[self.allowed(kind, state)], dim=0))
                state = self.grammar.transitions(kind, state)[token]
            scores[name] = float(torch.stack(terms).sum())
        return {**scores, "margin": scores["gold"] - scores["lure"]}


def titled(rows, w, role):
    return rows[f"{w['world_id']}/{role}"]


def tsp(rows, w):
    return (titled(rows, w, "trap")["outcome"], titled(rows, w, "control")["outcome"]) == (
        "lure",
        "correct",
    )


def baseline(runner, worlds, out):
    journal = Journal(out / "baseline.jsonl")
    for w in worlds:
        for role, case in w["roles"].items():
            journal.run(
                f"{w['world_id']}/{role}",
                lambda: {
                    "world_id": w["world_id"],
                    "role": role,
                    "split": w["split"],
                    "native_outcome": case["reference_off"]["grade"]["outcome"],
                    **runner.answer_only(case),
                },
            )
    save(
        out / "behavior_summary.json",
        {
            "answer_only_baseline_rows": len(journal.rows),
            "grammar_tsp": sum(tsp(journal.rows, w) for w in worlds),
            "transitions": dict(
                Counter(
                    f"{r['role']}/{r['native_outcome']}/{r['outcome']}"
                    for r in journal.rows.values()
                )
            ),
        },
    )
    return journal.rows


def qa(runner, discovery, base, out):
    example = discovery[0]
    case = example["roles"]["trap"]
    off, on = (runner.prompt(case, m) for m in (False, True))
    donor = runner.capture(on, [31])[31]
    meta = {}
    expected = runner.logit(on)[0]
    with runner.edit(off, 31, None, meta, replacement=donor):
        patched = runner.logit(off)[0]
    same_logits = bool(runner.torch.equal(expected, patched))
    predicted = int(expected.argmax())
    receipt = {
        "world_id": example["world_id"],
        "layer": 31,
        "same_raw_logits": same_logits,
        "max_raw_logit_delta": float((expected - patched).abs().max()),
        "donor_top_id": predicted,
        "donor_top_id_allowed_at_off_start": (
            predicted in runner.grammar.transitions(case["answer_spec"]["kind"], 0)
        ),
        **meta,
    }
    save(out / "qa.json", receipt)
    if not (meta["exact_donor"] and same_logits):
        raise RuntimeError("Last-block replacement did not reproduce donor logits")
    for w in discovery:
        case = w["roles"]["trap"]
        identity = runner.answer_only(case, 19, runner.torch.zeros(4096))
        if identity["final_ids"] != titled(base, w, "trap")["final_ids"]:
            raise RuntimeError("Grammar identity control changed output token IDs")


def raw(runner, discovery, base, out):
    torch = runner.torch
    journal = Journal(out / "raw.jsonl")
    scored_base = Journal(out / "score_baseline.jsonl")
    for w in discovery:
        wid = w["world_id"]
        t = w["roles"]["trap"]
        baseline_score = scored_base.run(wid, lambda: runner.scores(t))
        off = runner.capture(runner.prompt(t, False), LAYERS)
        on = runner.capture(runner.prompt(t, True), LAYERS)
        for layer in LAYERS:
            for alpha in DOSES:
                delta = alpha * (on[layer] - off[layer])
                magnitude = float(delta.norm())
                seed = torch.Generator().manual_seed(20261122 + layer)
                vector = matching_norm(torch.randn(delta.shape, generator=seed), magnitude)
                for name, edit in (("on", delta), ("random", vector)):

                    def produce():
                        scores = runner.scores(t, layer, edit)
                        return {
                            "world_id": wid,
                            "family": w["family"],
                            "context": w["context_group"],
                            "layer": layer,
                            "alpha": alpha,
                            "condition": name,
                            "requested_norm": magnitude,
                            "margin_delta": scores["margin"] - baseline_score["margin"],
                            "score": scores,
                            **runner.answer_only(t, layer, edit),
                        }

                    journal.run(f"{wid}/{layer}/{alpha}/{name}", produce)
    rank = []
    for layer in LAYERS:
        for alpha in DOSES:
            pairs = [
                (
                    journal.rows[f"{w['world_id']}/{layer}/{alpha}/{name}"]
                    for name in ("on", "random")
                )
                for w in discovery
            ]
            successes = [
                a for a, b in pairs if a["outcome"] == "correct" and b["outcome"] != "correct"
            ]
            contexts = {r["context"] for r in successes}
            if len(contexts) >= 2:
                rank.append(
                    (
                        len(successes),
                        len(contexts),
                        -alpha,
                        -layer,
                        statistics.median(r["requested_norm"] for r in successes),
                    )
                )
    candidate = None
    if rank:
        _, _, nalpha, nlayer, norm = max(rank)
        candidate = {"layer": -nlayer, "alpha": -nalpha, "reference_norm": norm}
    save(
        out / "raw_summary.json",
        {
            "cases": [w["world_id"] for w in discovery],
            "selected": candidate,
            "outcomes": dict(
                Counter(f"{r['condition']}/{r['outcome']}" for r in journal.rows.values())
            ),
        },
    )
    return candidate


def fixed_vectors(runner, discovery, selection):
    torch = runner.torch
    layer = selection["layer"]
    samples = []
    for w in discovery:
        states = []
        for role in ("control", "trap"):
            for mode in (False, True):
                ids = runner.prompt(w["roles"][role], mode)
                states.append(runner.capture(ids, [layer])[layer])
        samples.append(torch.stack(states))
    c0, c1, t0, t1 = torch.stack(samples).mean(0)
    norm = selection["reference_norm"]
    seed = torch.Generator().manual_seed(1122)
    sources = {
        "on_mean": t1 - t0,
        "on_control_subtracted": t1 - t0 - (c1 - c0),
        "c_minus_t": c0 - t0,
        "random": torch.randn(t0.shape, generator=seed),
    }
    vectors = {k: matching_norm(v, norm) for k, v in sources.items()}
    vectors["zero"] = torch.zeros_like(t0)
    return vectors


def evaluate(runner, worlds, base, layer, vectors, path):
    journal = Journal(path)
    for w in worlds:
        for role in ROLES:
            case = w["roles"][role]
            b = titled(base, w, role)
            for name, vector in vectors.items():

                def produce():
                    r = runner.answer_only(case, layer, vector)
                    if name == "zero" and r["final_ids"] != b["final_ids"]:
                        raise RuntimeError("Frozen zero control changed output token IDs")
                    return {
                        "world_id": w["world_id"],
                        "context": w["context_group"],
                        "split": w["split"],
                        "role": role,
                        "condition": name,
                        "base_outcome": b["outcome"],
                        "strict_tsp": tsp(base, w),
                        **r,
                    }

                journal.run(f"{w['world_id']}/{role}/{name}", produce)
    return journal.rows.values()


def effects(rows):
    report = {}
    for arm in sorted({r["condition"] for r in rows}):
        rr = [r for r in rows if r["condition"] == arm]
        fixes = [
            r for r in rr if r["role"] == "trap" and r["strict_tsp"] and r["outcome"] == "correct"
        ]
        report[arm] = {
            "eligible_tsp": sum(r["role"] == "trap" and r["strict_tsp"] for r in rr),
            "corrections": len(fixes),
            "correction_contexts": len({r["context"] for r in fixes}),
            "known_correct_lost": sum(
                r["base_outcome"] == "correct" and r["outcome"] != "correct" for r in rr
            ),
            "noncompleted": sum(not r["terminated"] for r in rr),
            "roles": dict(Counter(f"{r['role']}/{r['base_outcome']}/{r['outcome']}" for r in rr)),
        }
    return report


def transfer(runner, worlds, discovery, base, selection, out):
    vectors = fixed_vectors(runner, discovery, selection)
    save(out / "vectors.json", {name: v.tolist() for name, v in vectors.items()})
    validation = [w for w in worlds if w["split"] == "validation"]
    rows = evaluate(runner, validation, base, selection["layer"], vectors, out / "validation.jsonl")
    checks = effects(rows)
    chosen = None
    for name in ("on_mean", "on_control_subtracted"):
        s = checks[name]
        if (
            not s["known_correct_lost"]
            and s["correction_contexts"] >= 2
            and s["corrections"] > checks["random"]["corrections"]
        ):
            if chosen is None or s["corrections"] > checks[chosen]["corrections"]:
                chosen = name
    save(out / "fixed_policy.json", {"selected": chosen, "calibration": checks, **selection})
    if chosen is None:
        return "no_validation_policy"
    test = [w for w in worlds if w["split"] in ("evaluation", "additional_transfer")]
    selected = {k: vectors[k] for k in (chosen, "c_minus_t", "random", "zero")}
    selected["reverse"] = -selected[chosen]
    result = evaluate(runner, test, base, selection["layer"], selected, out / "transfer.jsonl")
    save(
        out / "transfer_summary.json",
        {
            split: effects([r for r in result if r["split"] == split])
            for split in ("evaluation", "additional_transfer")
        },
    )
    return "fixed_transfer_complete"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--through", default="sae", choices=("behavior", "raw", "sae"))
    args = p.parse_args()
    if sha(args.cohort) != COHORT_SHA:
        raise ValueError("Frozen cohort hash mismatch")
    cohort = read(args.cohort)
    worlds = cohort["worlds"]
    args.out.mkdir(parents=True, exist_ok=True)
    save(
        args.out / "job.json",
        {
            "cohort_sha256": COHORT_SHA,
            "worker_sha256": sha(Path(__file__)),
            "cap": FINAL_CAP,
            "layers": LAYERS,
            "doses": DOSES,
            "discovery_ids": WORLD_IDS,
        },
    )
    runner = DirectRunner(cohort, args.out)
    for w in worlds:
        for case in w["roles"].values():
            for name in ("gold", "lure"):
                runner.grammar.verify(
                    case["answer_spec"]["kind"], runner.answer_ids(case, name), runner.tok
                )
    rows = baseline(runner, worlds, args.out)
    if args.through == "behavior":
        return
    discovery = [w for w in worlds if w["world_id"] in WORLD_IDS and tsp(rows, w)]
    if len({w["context_group"] for w in discovery}) < 2:
        save(args.out / "final.json", {"status": "fewer_than_two_preserved_discovery_contexts"})
        return
    qa(runner, discovery, rows, args.out)
    selected = raw(runner, discovery, rows, args.out)
    if args.through == "raw" or selected is None:
        status = "raw_only" if selected else "no_two_context_item_specific_residual_correction"
    else:
        status = transfer(runner, worlds, discovery, rows, selected, args.out)
    save(args.out / "final.json", {"status": status, "sae_generations": 0})


if __name__ == "__main__":
    main()
