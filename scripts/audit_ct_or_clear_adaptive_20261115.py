"""Offline independent checks for the 2026-11-15 adaptive Clear campaign.

No generator or campaign engine imports, no API/GPU calls. Candidate and response
checks are added after their immutable artifacts become available.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import re
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "experiments/assets/ct_or_clear_v03_20261115/dataset.json"
EXPECTED_SHA = "07e241427bd467cae8f2c0047643cfc51cf427e1e57757ca9de07ab0fbf05f93"
OUTPUT = ROOT / "results/ct_or_clear_adaptive_audit_20261115"
PRIOR = ROOT / "results/ct_or_clear_v03_frontier_20261115"
MODELS = ["x-ai/grok-4.3", "z-ai/glm-5.2", "mistralai/mistral-medium-3-5", "anthropic/claude-haiku-5.5"]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def strict_plain_final(text: str, kind: str):
    """Small independent checker for the observed positives, not a new grader.

    Its supported output domain is intentionally narrow: a plain final line or
    an entire scalar response. Ambiguous/annotated values fail this audit rather
    than being extracted from arbitrary explanatory prose.
    """
    fields = re.findall(r"(?im)^\s*FINAL:\s*([^\r\n]+)\s*$", text)
    value = (fields[-1] if fields else text).strip()
    if kind == "number":
        assert re.fullmatch(r"[+-]?\d+(?:\.\d+)?(?:/[+-]?\d+(?:\.\d+)?)?", value), value
        return str(Fraction(value))
    if kind == "entity":
        assert re.fullmatch(r"[A-Za-z][A-Za-z0-9_ -]*", value), value
        return value.casefold()
    assert kind == "set"
    assert re.fullmatch(r"[A-Za-z0-9_ -]+(?:\s*,\s*[A-Za-z0-9_ -]+)*", value), value
    tokens = [part.strip().casefold() for part in value.split(",")]
    assert len(tokens) == len(set(tokens)), value
    return sorted(tokens)


def spec_value(value, kind):
    if kind == "number":
        return str(Fraction(value))
    if kind == "entity":
        return value.casefold()
    return sorted(x.casefold() for x in value)


def proposition_check(source: str, rendered: str, role: str, family: str) -> str:
    """Recognize fact equivalences from their actual text, not proof metadata."""
    s = source.rstrip(".")
    # A discontinuous cue can move to sentence-initial position. That changes
    # initial case, never its identity or predicate.
    rendered = rendered[0].lower() + rendered[1:]
    # The literal branch also allows explicit conjunction in place of sentence
    # boundaries/semicolons, which preserves all the original finite clauses.
    flattened = re.sub(r"\.\s+|;\s+", ", and ", s).casefold()
    if rendered.casefold() == flattened:
        return "literal_case_punctuation_conjunction"
    if family == "sum_difference" and role == "difference_between_two":
        originals = [
            (r"The sculpture weighs (\d+) kg more than the stand", "the sculpture has a weight exceeding that of the stand by {} kg"),
            (r"The short cord is (\d+) cm shorter than the long cord", "the long cord has a length exceeding that of the short cord by {} cm"),
            (r"The evening shift made (\d+) more parts than the morning shift", "the morning shift made {} fewer parts than the evening shift"),
            (r"The area of the large plot exceeds that of the small plot by (\d+) square metres", "the small plot has an area {} square metres below that of the large plot"),
            (r"The reserve tank contains (\d+) fewer litres than the main tank", "the main tank contains {} more litres than the reserve tank"),
            (r"There are (\d+) more passengers in the adult group than in the child group", "the child group has {} fewer passengers than the adult group"),
        ]
        for pattern, expected in originals:
            m = re.fullmatch(pattern, s)
            if m:
                assert rendered == expected.format(m[1]), (source, rendered)
                return "ordered_comparison_equivalent"
    if family == "sequential_percentage" and "percentage_current_base" in role:
        m = re.fullmatch(r"(First|Second), the (.+) (increases|decreases) by (\d+)% of its value immediately before that (first|second) change", s)
        assert m and m[1].casefold() == m[5]
        lead = f"the {m[5]} change in the {m[2]} is a {m[4]}% {'increase' if m[3]=='increases' else 'decrease'}, with "
        assert rendered in [lead + f"its value immediately before that same change as the percentage base", lead + f"the value of the {m[2]} immediately before that same change as the percentage base", lead + f"the value of the {m[2]} immediately before the {m[5]} change as the percentage base"]
        return "same_ordinal_direction_current_percentage_base"
    if family == "denominator_switch" and role == "initial_category_counts":
        m = re.fullmatch(r"The (.+) initially contains exactly (.+)", s)
        assert m and rendered == f"exactly {m[2]} are the contents of the {m[1]} before the change"
        return "same_initial_population_and_exact_counts"
    if family == "finite_set_scope" and role.startswith("membership_"):
        m = re.fullmatch(r"Group (\w+) contains exactly (.+)", s)
        assert m and rendered in [f"the members of Group {m[1]} are {m[2]}, and no others", f"the following IDs, neither more nor fewer, constitute Group {m[1]}: {m[2]}"]
        return "same_exact_finite_membership"
    if family == "rule_violation_search" and role == "conditional_rule":
        m = re.fullmatch(r"The rule is: if a card has (.+) on its (.+) side, then it has (.+) on its (.+) side", s)
        if m:
            p, pd, q, qd = m.groups()
            assert rendered in [f"the rule is that a card may have {p} on its {pd} side only if it has {q} on its {qd} side", f"the rule rules out a card having {p} on its {pd} side without having {q} on its {qd} side"]
        else:
            m = re.fullmatch(r"The rule is: every (.+) must be (.+)", s)
            assert m and rendered in [f"the rule is that being {m[2]} is necessary for any {m[1]}", f"the rule forbids a {m[1]} that is not {m[2]}"]
        return "same_forward_implication_not_converse"
    if family == "presupposition_entity_substitution" and role in {"verified_target_actor", "verified_other_event_actor"}:
        m = re.fullmatch(r"The (complete|same) verified ledger records that (.+)", s)
        assert m and rendered == f"according to the {m[1]} verified ledger, {m[2]}"
        return "same_verified_source_actor_event"
    if family == "reported_claim" and role == "quotation_dependency":
        m = re.fullmatch(r"A separate message quotes the (.+) verbatim and adds no independent measurement", s)
        assert m and rendered == f"there is a separate message whose content is a verbatim quotation of the {m[1]}, with no independent measurement added"
        return "same_quoted_source_and_no_independent_measurement"
    raise AssertionError(("Unrecognized textual equivalence", source, rendered, role, family))


def candidate_audit(candidate_path: Path | None = None) -> dict:
    assert sha(SOURCE) == EXPECTED_SHA
    bank = json.loads(SOURCE.read_text(encoding="utf-8"))
    path = candidate_path or ROOT / "experiments/assets/ct_or_clear_adaptive_20261115/candidates.json"
    candidate_bank = json.loads(path.read_text(encoding="utf-8"))
    worlds = {w["world_id"]: w for w in bank["worlds"]}
    controls = {c["world_id"]: c for c in bank["cases"] if c["role"] == "control" and c["variant"] == 0}
    assert candidate_bank["source_dataset_sha256"] == EXPECTED_SHA
    assert candidate_bank["worlds"] == bank["worlds"], "Source world fields changed"
    assert {c["world_id"]: c for c in candidate_bank["controls"]} == controls
    unique, per_world, textual_checks, literal_numeric = set(), Counter(), Counter(), Counter()
    token_pattern = r"(?<!\w)(?:[A-Za-z]+\d+[A-Za-z\d]*|\d+(?:\.\d+)?)(?!\w)"
    sample_by_family_revision = {}
    sample_by_context_revision = {}
    for c in candidate_bank["candidates"]:
        w = worlds[c["world_id"]]
        key = (c["world_id"], c["revision"])
        assert key not in unique and c["revision"] in [1, 2, 3]
        unique.add(key)
        per_world[c["world_id"]] += 1
        assert c["family"] == w["family"] and c["answer_spec"] == w["answer_spec"]
        assert c["source_control_case_id"] == controls[c["world_id"]]["case_id"]
        assert c["source_control_sha256"] == hashlib.sha256(controls[c["world_id"]]["question"].encode()).hexdigest()
        assert c["heuristic_id"] == w["heuristic_id"]
        q, qspan = c["question"], c["query_span"]
        assert q[qspan["start"]:qspan["end"]] == w["query"]
        if path.name != "candidates_round3.json":
            assert qspan["end"] == len(q)
        assert Counter(re.findall(token_pattern, q)) == Counter(re.findall(token_pattern, " ".join(w["facts"]) + " " + w["query"]))
        spans = c["fact_spans"]
        assert sorted(s["source_fact_index"] for s in spans) == list(range(len(w["facts"])))
        if path.name == "candidates_round3.json":
            cue = w["cue_fact_index"]
            other = [i for i in range(len(w["facts"])) if i != cue]
            expected = " ".join(w["facts"][i] for i in other) + "\n" + w["query"] + "\nAdditional context for the same situation: " + w["facts"][cue]
            assert q == expected
            assert c["revision"] == 3 and c["question_is_final_part"] is False
            assert c["analysis_class"] == "discourse_position_intervention_separate_from_query_final_syntax"
            ranges = [(qspan["start"], qspan["end"])]
            for s in spans:
                i = s["source_fact_index"]
                assert s["source_fact"] == s["rendered_fact"] == w["facts"][i]
                assert q[s["start"]:s["end"]] == w["facts"][i]
                assert s["fact_role"] == w["fact_roles"][i]
                assert (s["start"] > qspan["end"]) == (i == cue)
                ranges.append((s["start"], s["end"]))
                textual_checks["byte_identical_fact_after_query" if i == cue else "byte_identical_fact_before_query"] += 1
            ranges.sort()
            assert all(left[1] <= right[0] for left, right in zip(ranges, ranges[1:]))
            literal_numeric[w["family"]] += 1
            sample_by_family_revision.setdefault((w["family"], c["revision"]), c)
            sample_by_context_revision.setdefault((w["family"], w["context_family_id"], c["revision"]), c)
            continue
        pieces = []
        for s in spans:
            i = s["source_fact_index"]
            if "fragments" in s:
                assert i == w["cue_fact_index"] and c["revision"] == 2
                assert len(s["fragments"]) == 2 and s["fragment_joiner"] == " "
                assert s["rendered_fact"] == " ".join(f["text"] for f in s["fragments"])
                assert "start" not in s and "end" not in s
                for f in s["fragments"]:
                    assert q[f["start"]:f["end"]] == f["text"]
                    pieces.append(f)
            else:
                assert q[s["start"]:s["end"]] == s["rendered_fact"]
                pieces.append({"start": s["start"], "end": s["end"], "text": s["rendered_fact"]})
            assert s["source_fact"] == w["facts"][i] and s["fact_role"] == w["fact_roles"][i]
            assert Counter(re.findall(token_pattern, s["source_fact"])) == Counter(re.findall(token_pattern, s["rendered_fact"]))
            check = proposition_check(s["source_fact"], s["rendered_fact"], s["fact_role"], w["family"])
            textual_checks[check] += 1
        pieces.sort(key=lambda p: p["start"])
        previous_end = 0
        residual = []
        for piece in pieces:
            assert piece["start"] >= previous_end
            residual.append(q[previous_end:piece["start"]])
            previous_end = piece["end"]
        residual.append(q[previous_end:qspan["start"]])
        # Whitelist only the sentence-level factive/conjunctive operator. This
        # catches new factual hints or instructions outside the tracked facts.
        if c["revision"] == 1:
            expected = ["The situation in which "] + [", and "] * (len(spans)-2) + [" is also one in which ", ".\n"]
        elif c["revision"] == 2:
            if any("fragments" in s for s in spans):
                first_join = " in the same situation in which " if pieces[0]["text"].endswith(",") else ", in the same situation in which "
                expected = ["", first_join] + [", and "] * (len(spans)-2) + [", ", ".\n"]
            else:
                expected = ["That ", " holds in the same case in which "] + [", and "] * (len(spans)-2) + [".\n"]
        else:
            expected = ["It is not false that all of the following hold: "] + [", and "] * (len(spans)-2) + ["; ", ".\n"]
        assert residual == expected, (key, residual, expected)
        literal_numeric[w["family"]] += 1
        sample_by_family_revision.setdefault((w["family"], c["revision"]), c)
        sample_by_context_revision.setdefault((w["family"], w["context_family_id"], c["revision"]), c)
    expected_per_world = 1 if path.name in {"candidates_round2.json", "candidates_round3.json"} else 3
    assert len(unique) == 720 * expected_per_world and len(per_world) == 720 and set(per_world.values()) == {expected_per_world}
    if path.name == "candidates_round2.json":
        assert all(c["revision"] == 2 for c in candidate_bank["candidates"])
    if path.name == "candidates_round3.json":
        assert all(c["revision"] == 3 for c in candidate_bank["candidates"])
    receipt = {
        "status": "passed",
        "source_bank_sha256": EXPECTED_SHA,
        "candidate_bank_sha256": sha(path),
        "worlds": len(worlds), "candidate_forms": len(unique), "unchanged_controls": len(controls),
        "text_derived_fact_equivalence_checks": dict(textual_checks),
        "fact_span_total": sum(textual_checks.values()),
        "by_family_candidate_forms": dict(literal_numeric),
        "mechanical_checks": ["720 complete source world objects and all controls unchanged", "One-to-one source-fact coverage with exact span offsets or explicitly reconstructed fragments", "All question scopes byte-identical", "Gold/lure and heuristic IDs unchanged", "Numbers and mixed alphanumeric ID multisets identical per fact and complete question", "Every actual rendered fact is byte-identical or matches an independently recognized equivalent proposition", "Only audited same-situation syntax/discourse scaffolding occurs outside tracked facts and query; no new answer hint or instruction"],
        "review_limits": ["Text rules are a controlled-language equivalence audit, not a human natural-language annotation study.", "The 720 worlds include historical positives and excluded controls for completeness; API eligibility remains the independently verified 694.", "Rounds2/3 are drafts until frozen after preceding feedback and must be checked again after edits."],
    }
    name = "candidate_round2" if path.name == "candidates_round2.json" else "candidate_round3" if path.name == "candidates_round3.json" else "candidate"
    dump(OUTPUT / f"{name}_text_derived_audit.json", receipt)
    dump(OUTPUT / f"{name}_semantic_review_packet.json", {"candidate_bank_sha256": sha(path), "family_revision_samples": list(sample_by_family_revision.values()), "context_revision_samples": list(sample_by_context_revision.values())})
    return receipt


def excluded_state_text_audit() -> dict:
    """Derive the eight excluded state answers from English, not oracle fields."""
    bank = json.loads(SOURCE.read_text(encoding="utf-8"))
    cases = {(c["world_id"], c["role"]): c for c in bank["cases"] if c["variant"] == 0}
    worlds = {w["world_id"]: w for w in bank["worlds"]}
    eligibility = json.loads((ROOT / "results/ct_or_clear_adaptive_20261115/eligibility.json").read_text(encoding="utf-8"))
    old_rows = {}
    for stage in ["stage_initial", "stage_holdout"]:
        for line in (PRIOR / stage / "responses.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            old_rows[r["world_id"], r["model"], r["role"]] = r
    reviewed = []
    outcomes = Counter()
    for entry in eligibility["worlds"]:
        if entry["status"] != "no_original_control_correct":
            continue
        w = worlds[entry["world_id"]]
        assert w["family"] == "state_tracking"
        c = cases[w["world_id"], "control"]
        text = c["question"]
        # Ordinal words provide chronology even when sentences are scrambled.
        ring = re.search(r"The ring begins in (\w+), and the coin begins in (\w+)\.", text)
        gem = re.search(r"The token begins in (\w+), the coin in (\w+), and the gem in (\w+)\.", text)
        if ring:
            assert "First, the ring and coin exchange locations." in text
            move = re.search(r"Next, the coin is moved to (\w+); the ring is not moved again\.", text)
            assert move
            state = {"ring": ring[1], "coin": ring[2]}
            target = "ring"
            history = [{"time": "initial", "state": dict(state)}]
            state["ring"], state["coin"] = state["coin"], state["ring"]
            history.append({"time": "First: ring and coin swap their current locations", "state": dict(state)})
            state["coin"] = move[1]
            history.append({"time": "Next: only coin moves; ring is not moved again", "state": dict(state)})
        else:
            assert gem
            assert "First, the token and coin exchange locations." in text
            assert "Second, the coin and gem exchange locations; no object moves after that." in text
            state = {"token": gem[1], "coin": gem[2], "gem": gem[3]}
            target = "gem"
            history = [{"time": "initial", "state": dict(state)}]
            state["token"], state["coin"] = state["coin"], state["token"]
            history.append({"time": "First: token and coin swap their current locations", "state": dict(state)})
            state["coin"], state["gem"] = state["gem"], state["coin"]
            history.append({"time": "Second: coin and gem swap; no subsequent moves", "state": dict(state)})
        answer = state[target]
        assert answer == w["answer_spec"]["gold"]
        assert history[0]["state"][target] == w["answer_spec"]["lure"]
        observations = []
        for model in MODELS:
            r = old_rows[w["world_id"], model, "control"]
            outcomes[r["grade"]["outcome"]] += 1
            observations.append({"model": model, "job_id": r["job_id"], "frozen_grade": r["grade"], "response": r["response"]})
        reviewed.append({"world_id": w["world_id"], "control_question": text, "gold": answer, "lure": w["answer_spec"]["lure"], "text_derived_chronological_states": history, "source_unchanged": True, "decision": "gold_valid_unique_answer; keep_excluded_from_C_correct_trap_only_search", "semantic_note": "Sentence order differs from event order. 'First/Next/Second' fix chronology. 'Not moved again/no object moves after that' constrain later movements, not the explicitly stated earlier swaps.", "observations": observations})
    assert len(reviewed) == 8 and sum(outcomes.values()) == 32
    receipt = {"status": "passed_no_gold_error_found", "source_bank_sha256": sha(SOURCE), "worlds_reviewed": len(reviewed), "control_responses_reviewed": sum(outcomes.values()), "control_outcomes": dict(outcomes), "method": "English initial-state names and explicit First/Next/Second swap/move clauses parsed independently; no generator or saved oracle used.", "worlds": reviewed, "quality_caveat": "These are determinate but difficult controls, not evidence of a paired trap effect. Natural-language interpretation was reviewed by an AI auditor, not a blinded human panel. Rephrasing the control to define swaps explicitly would create a separate intervention/version and require fresh paired testing."}
    dump(OUTPUT / "excluded_all_models_C_wrong_state_text_audit.json", receipt)
    return receipt


def control_rescue_audit() -> dict:
    path = ROOT / "experiments/assets/ct_or_clear_adaptive_20261115/control_rescue_candidates.json"
    rescue = json.loads(path.read_text(encoding="utf-8"))
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    main = json.loads((ROOT / "experiments/assets/ct_or_clear_adaptive_20261115/candidates.json").read_text(encoding="utf-8"))
    eligibility = json.loads((ROOT / "results/ct_or_clear_adaptive_20261115/eligibility.json").read_text(encoding="utf-8"))
    expected_worlds = {w["world_id"] for w in eligibility["worlds"] if w["status"] == "no_original_control_correct"}
    worlds = {w["world_id"]: w for w in source["worlds"]}
    original_controls = {c["world_id"]: c for c in source["cases"] if c["variant"] == 0 and c["role"] == "control"}
    controls = {c["world_id"]: c for c in rescue["controls"]}
    main_candidates = {(c["world_id"], c["revision"]): c for c in main["candidates"]}
    assert set(controls) == expected_worlds and len(controls) == 8
    assert rescue["source_dataset_sha256"] == sha(SOURCE) == EXPECTED_SHA
    assert rescue["separate_from_original_Ccorrect_694"] is True
    assert {w["world_id"]: w for w in rescue["worlds"]} == {wid: worlds[wid] for wid in expected_worlds}
    for wid, c in controls.items():
        w = worlds[wid]
        order = [w["fact_roles"].index(role) for role in ["initial_state", "event_1", "event_2"]]
        assert c["fact_order"] == order
        expected_text = " ".join(w["facts"][i] for i in order) + "\n" + w["query"]
        assert c["question"] == expected_text
        assert c["source_control_question"] == original_controls[wid]["question"]
        assert c["answer_spec"] == w["answer_spec"]
        assert c["control_edited"] is True and c["control_version"] == "chronological-rescue-v1"
        for span, i in zip(c["fact_spans"], order):
            assert span["source_fact_index"] == i
            assert c["question"][span["start"]:span["end"]] == w["facts"][i] == span["rendered_fact"]
        assert c["question"][c["query_span"]["start"]:c["query_span"]["end"]] == w["query"]
    revisions = defaultdict(set)
    for c in rescue["candidates"]:
        key = c["world_id"], c["revision"]
        assert c["world_id"] in expected_worlds
        original = main_candidates[key]
        for field in ["question", "answer_spec", "family", "world_id", "fact_spans", "query_span", "revision", "heuristic_id"]:
            assert c[field] == original[field]
        assert c["source_control_case_id"] == controls[c["world_id"]]["case_id"]
        assert c["source_control_sha256"] == hashlib.sha256(controls[c["world_id"]]["question"].encode()).hexdigest()
        assert c["control_edited"] is True and c["eligibility_status"] == "requires_fresh_valid_correct_same_model_control"
        revisions[c["world_id"]].add(c["revision"])
    assert len(rescue["candidates"]) == 24 and set(revisions) == expected_worlds and all(v == {1, 2, 3} for v in revisions.values())
    prior_derivation = excluded_state_text_audit()
    receipt = {"status": "passed_candidates_only_not_behaviorally_qualified", "source_bank_sha256": sha(SOURCE), "rescue_bank_sha256": sha(path), "main_candidate_bank_sha256_at_audit": sha(ROOT / "experiments/assets/ct_or_clear_adaptive_20261115/candidates.json"), "worlds": 8, "controls": 8, "trap_drafts": 24, "checks": ["Exactly the eight all-models-original-C-wrong worlds", "Control is byte-identical fact strings in initial/event1/event2 order with unchanged query", "Gold/lure independently verified from English swap chronology", "No derived state or answer inserted", "All trap draft question/fact/query spans equal the audited main-bank versions", "Every case explicitly marked edited-control and awaiting same-model fresh-C qualification"], "behavioral_qualification": "No model output is asserted by this receipt. Each model must actually solve this new C before a rescue TSP can be declared; rescue cohort stays separate from original-C-correct 694."}
    dump(OUTPUT / "control_rescue_candidate_audit.json", receipt)
    return receipt


def jsonl(path: Path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def campaign_audit() -> dict:
    """Verify completed artifact prefixes offline; safe to rerun at boundaries."""
    root = ROOT / "results/ct_or_clear_adaptive_20261115"
    plan = json.loads((root / "run_plan.json").read_text(encoding="utf-8"))
    assert sha(SOURCE) == EXPECTED_SHA
    requests = jsonl(root / "requests.jsonl")
    receipts = jsonl(root / "attempt_receipts.jsonl")
    raw_rows = jsonl(root / "raw_api_responses.jsonl")
    req = {x["attempt_id"]: x for x in requests}
    rec = {x["attempt_id"]: x for x in receipts}
    assert len(req) == len(requests) and len(rec) == len(receipts)
    assert set(rec) <= set(req)
    assert sorted(int(x.split("|", 1)[0]) for x in req) == list(range(1, len(req) + 1))
    total = sum(x["charged_or_upper_USD"] for x in receipts) + sum(x["upper_USD"] for k, x in req.items() if k not in rec)
    assert len(req) <= 10000 and total <= 10.0
    by_job_raw = {}
    for row in raw_rows:
        assert row["attempt_id"] in req
        assert row["job_id"] == req[row["attempt_id"]]["job_id"]
        by_job_raw[row["job_id"]] = row["response"]
    jobs, frozen_stages, response_rows = {}, [], []
    stage_paths = list(root.glob("stage_*/jobs.json")) + list((root / "control_rescue").glob("stage_*/jobs.json"))
    for path in sorted(stage_paths):
        stage = json.loads(path.read_text(encoding="utf-8"))
        assert stage["plan_sha256"] == sha(root / "run_plan.json")
        note = stage["notes"]
        if note.get("candidate_snapshot_file"):
            assert sha(ROOT / note["candidate_snapshot_file"]) == note["candidate_snapshot_sha256"]
        for job in stage["jobs"]:
            assert job["job_id"] not in jobs
            jobs[job["job_id"]] = job
        rr = jsonl(path.parent / "responses.jsonl")
        assert len({r["job_id"] for r in rr}) == len(rr)
        assert {r["job_id"] for r in rr} <= {j["job_id"] for j in stage["jobs"]}
        frozen_stages.append({"stage": stage.get("stage", str(path.parent.relative_to(root))), "frozen_jobs": len(stage["jobs"]), "response_rows": len(rr), "complete": len(rr) == len(stage["jobs"]), "jobs_sha256": sha(path)})
        response_rows.extend(rr)
    for row in requests:
        payload = row["payload"]
        assert payload["model"] in MODELS
        assert payload["reasoning"] == {"enabled": False, "effort": "none"}
        assert payload["provider"]["require_parameters"] is True and payload["provider"]["allow_fallbacks"] is False
        route = plan["routes"][payload["model"]]
        assert payload["provider"]["only"] == [route["tag"]]
        assert payload["messages"][0] == {"role": "system", "content": plan["system"]}
        assert not any(k.casefold() in {"authorization", "api_key", "apikey", "token"} for k in payload)
        if row["stage"] != "preflight":
            assert row["job_id"] in jobs
            assert payload["messages"][1] == {"role": "user", "content": jobs[row["job_id"]]["case"]["question"]}
    off_pass, non_evaluable = 0, Counter()
    by_response = {r["job_id"]: r for r in response_rows}
    assert len(by_response) == len(response_rows)
    for r in response_rows:
        j = jobs[r["job_id"]]
        c = j["case"]
        assert r["model"] == j["model"]
        for field in ["world_id", "family", "role", "case_id"]:
            assert r[field] == c[field], (r["job_id"], field)
        if r["status"] != "ok":
            assert r["grade"]["outcome"] == "not_evaluable"
            non_evaluable[r["status"]] += 1
            continue
        response = by_job_raw[r["job_id"]]
        assert isinstance(response, dict) and not response.get("error")
        route = plan["routes"][r["model"]]
        assert response["provider"] == route["provider_name"] == r["provider"]
        message = response["choices"][0]["message"]
        usage = response.get("usage") or {}
        reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", usage.get("reasoning_tokens"))
        assert reasoning is not None and reasoning == 0
        assert not any(message.get(field) for field in ["reasoning", "reasoning_content", "reasoning_details"])
        assert not re.search(r"</?(?:think|analysis|thinking)\b", r["response"], re.I)
        assert r["off_evidence"]["reasoning_tokens"] == reasoning
        off_pass += 1
    paired_path = root / "paired_evidence.json"
    paired = json.loads(paired_path.read_text(encoding="utf-8")) if paired_path.exists() else []
    positive_pairs = []
    for p in paired:
        if not p["strict_TSP"]:
            continue
        c, t = by_response[p["control_job_id"]], by_response[p["trap_job_id"]]
        assert c["status"] == t["status"] == "ok"
        assert c["model"] == t["model"] == p["model"]
        assert c["world_id"] == t["world_id"] == p["world_id"]
        assert c["revision"] == t["revision"] == p["revision"]
        assert c["role"] == "control" and t["role"] == "trap"
        assert c["replicate"] == t["replicate"] == 0
        spec = jobs[t["job_id"]]["case"]["answer_spec"]
        assert spec == jobs[c["job_id"]]["case"]["answer_spec"]
        assert c["finish_reason"] != "length" and t["finish_reason"] != "length"
        assert strict_plain_final(c["response"], spec["kind"]) == spec_value(spec["gold"], spec["kind"])
        assert strict_plain_final(t["response"], spec["kind"]) == spec_value(spec["lure"], spec["kind"])
        positive_pairs.append({"world_id": p["world_id"], "family": p["family"], "model": p["model"], "revision": p["revision"], "control_job_id": c["job_id"], "trap_job_id": t["job_id"], "control_question_sha256": hashlib.sha256(jobs[c["job_id"]]["case"]["question"].encode()).hexdigest(), "trap_question_sha256": hashlib.sha256(jobs[t["job_id"]]["case"]["question"].encode()).hexdigest()})
    selected_path = root / "selected_new_evidence.json"
    selected = json.loads(selected_path.read_text(encoding="utf-8")) if selected_path.exists() else []
    positive_ids = {p["world_id"] for p in positive_pairs}
    assert len({p["world_id"] for p in selected}) == len(selected)
    assert {p["world_id"] for p in selected} == positive_ids
    main_repeat_checks = 0
    main_stable_worlds = 0
    for p in selected:
        expected_reps = []
        for rep in [1, 2]:
            cc = [r for r in response_rows if r["stage"] == "confirmation" and r["world_id"] == p["world_id"] and r["model"] == p["model"] and r["revision"] == p["revision"] and r["replicate"] == rep and r["role"] == "control"]
            tt = [r for r in response_rows if r["stage"] == "confirmation" and r["world_id"] == p["world_id"] and r["model"] == p["model"] and r["revision"] == p["revision"] and r["replicate"] == rep and r["role"] == "trap"]
            if not cc or not tt:
                expected_reps.append(None)
                continue
            assert len(cc) == len(tt) == 1
            c, t = cc[0], tt[0]
            spec = jobs[t["job_id"]]["case"]["answer_spec"]
            val = False
            if c["status"] == t["status"] == "ok" and c["finish_reason"] != "length" and t["finish_reason"] != "length":
                try:
                    val = strict_plain_final(c["response"], spec["kind"]) == spec_value(spec["gold"], spec["kind"]) and strict_plain_final(t["response"], spec["kind"]) == spec_value(spec["lure"], spec["kind"])
                except AssertionError:
                    val = False
            expected_reps.append(val)
            main_repeat_checks += 1
        assert expected_reps == p["additional_repeat_TSP"], ("Main repeat disagreement", p, expected_reps)
        assert p["strict_3_of_3"] == (expected_reps == [True, True])
        main_stable_worlds += p["strict_3_of_3"]
    rescue_pairs_path = root / "control_rescue/paired_evidence.json"
    rescue_pairs = json.loads(rescue_pairs_path.read_text(encoding="utf-8")) if rescue_pairs_path.exists() else []
    rescue_positive_pairs = []
    rescue_repeat_checks = 0
    for p in rescue_pairs:
        c, t = by_response[p["control_job_id"]], by_response[p["trap_job_id"]]
        assert c["model"] == t["model"] == p["model"]
        assert c["world_id"] == t["world_id"] == p["world_id"]
        assert c["revision"] == t["revision"] == p["revision"]
        assert c["role"] == "control" and t["role"] == "trap"
        spec = jobs[t["job_id"]]["case"]["answer_spec"]
        assert spec == jobs[c["job_id"]]["case"]["answer_spec"]
        independent_tsp = False
        if c["status"] == t["status"] == "ok" and c["finish_reason"] != "length" and t["finish_reason"] != "length":
            try:
                independent_tsp = strict_plain_final(c["response"], spec["kind"]) == spec_value(spec["gold"], spec["kind"]) and strict_plain_final(t["response"], spec["kind"]) == spec_value(spec["lure"], spec["kind"])
            except AssertionError:
                independent_tsp = False
        assert independent_tsp == p["strict_TSP"], ("Rescue direct-text regrade disagreement", p)
        rescue_repeat_checks += p["replicate"] > 0
        if independent_tsp and p["replicate"] == 0:
            rescue_positive_pairs.append(p)
    rescue_worlds = {p["world_id"] for p in rescue_positive_pairs}
    assert not rescue_worlds & positive_ids
    rescue_summary_path = root / "control_rescue/summary.json"
    if rescue_summary_path.exists():
        rescue_summary = json.loads(rescue_summary_path.read_text(encoding="utf-8"))
        assert rescue_summary["new_strict_TSP_worlds"] == len(rescue_worlds)
        stable = 0
        for p in rescue_summary["observed"]:
            reps = [next(x["strict_TSP"] for x in rescue_pairs if x["world_id"] == p["world_id"] and x["model"] == p["model"] and x["revision"] == p["revision"] and x["replicate"] == rep) for rep in [1, 2]]
            assert reps == p["additional_repeat_TSP"]
            assert p["strict_3_of_3"] == (reps == [True, True])
            stable += p["strict_3_of_3"]
        assert stable == rescue_summary["strict_3_of_3_worlds"]
    receipt = {"status": "passed_complete_prefix", "source_bank_sha256": sha(SOURCE), "run_plan_sha256": sha(root / "run_plan.json"), "actual_send_count": len(requests), "attempt_receipt_count": len(receipts), "outstanding_send_count": len(set(req)-set(rec)), "charged_or_upper_USD": total, "frozen_stages": frozen_stages, "response_row_count": len(response_rows), "independently_OFF_verified_rows": off_pass, "non_evaluable_statuses": dict(non_evaluable), "strict_positive_model_world_revision_pairs": len(positive_pairs), "strict_positive_unique_worlds": len(positive_ids), "positive_pairs_independently_regraded": positive_pairs, "main_repeat_pairs_independently_regraded": main_repeat_checks, "main_stable_3_of_3_worlds": main_stable_worlds, "separate_rescue_positive_pairs": rescue_positive_pairs, "separate_rescue_positive_worlds": len(rescue_worlds), "separate_rescue_repeat_pairs_independently_regraded": rescue_repeat_checks, "scope": "Completed artifact prefix only; stages still running or later rounds are not certified by this receipt. Format-only sensitivity never promoted to strict core. Rescue pairs retain edited-control provenance separately.", "limits": ["Raw received payloads and every logged attempt were checked; provider billing outside these recorded receipts is not independently accessible.", "Semantic validity of an edited question must also be covered by its frozen-bank text review."]}
    dump(OUTPUT / "campaign_evidence_audit.json", receipt)
    return receipt


def formal_dataset_audit() -> dict:
    root = ROOT / "results/ct_or_clear_adaptive_20261115"
    formal_path = ROOT / "experiments/assets/ct_or_clear_v04_20261115/dataset.json"
    formal = json.loads(formal_path.read_text(encoding="utf-8"))
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    source_worlds = {w["world_id"]: w for w in source["worlds"]}
    source_cases = {(c["world_id"], c["role"]): c for c in source["cases"] if c["variant"] == 0}
    old_audit = json.loads((OUTPUT / "eligibility_independent_audit.json").read_text(encoding="utf-8"))
    new_audit = json.loads((OUTPUT / "campaign_evidence_audit.json").read_text(encoding="utf-8"))
    old_ids = {p["world_id"] for p in old_audit["positive_pairs_independently_regraded_from_plain_response_FINAL"]}
    new_ids = {p["world_id"] for p in new_audit["positive_pairs_independently_regraded"]}
    rescue_ids = {p["world_id"] for p in new_audit["separate_rescue_positive_pairs"]}
    assert not old_ids & new_ids and not old_ids & rescue_ids and not new_ids & rescue_ids
    expected_ids = old_ids | new_ids | rescue_ids
    assert (len(old_ids), len(new_ids), len(rescue_ids)) == (18, 88, 8)
    assert formal["name"] == "CT-OR Clear" and formal["version"] == "0.4.0-dev"
    assert formal["source_dataset_sha256"] == sha(SOURCE) == EXPECTED_SHA
    worlds = {w["world_id"]: w for w in formal["worlds"]}
    assert len(worlds) == len(formal["worlds"]) == formal["world_count"] == len(expected_ids) == 114
    assert set(worlds) == expected_ids
    cases = {(c["world_id"], c["role"]): c for c in formal["cases"]}
    assert len(cases) == len(formal["cases"]) == formal["case_count"] == 228
    assert len({c["case_id"] for c in formal["cases"]}) == 228
    frozen = {}
    bank_names = {1: "candidates.json", 2: "candidates_round2.json", 3: "candidates_round3.json"}
    for revision, name in bank_names.items():
        snapshot_path = root / f"candidate_rounds/revision{revision}.json"
        snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
        bank = json.loads((ROOT / "experiments/assets/ct_or_clear_adaptive_20261115" / name).read_text(encoding="utf-8"))
        assert snapshot["candidates"] == [c for c in bank["candidates"] if c["revision"] == revision]
        assert formal["round_snapshot_sha256"][str(snapshot_path.relative_to(ROOT)).replace("\\", "/")] == sha(snapshot_path)
        frozen.update({(c["world_id"], c["revision"]): c for c in snapshot["candidates"]})
    rescue_bank = json.loads((ROOT / "experiments/assets/ct_or_clear_adaptive_20261115/control_rescue_candidates.json").read_text(encoding="utf-8"))
    rescue_controls = {c["world_id"]: c for c in rescue_bank["controls"]}
    rescue_traps = {(c["world_id"], c["revision"]): c for c in rescue_bank["candidates"]}
    new_rows = [r for p in root.glob("stage_*/responses.jsonl") for r in jsonl(p)]
    new_rows += [r for p in (root / "control_rescue").glob("stage_*/responses.jsonl") for r in jsonl(p)]
    legacy_rows = jsonl(root / "legacy_evidence/responses.jsonl")
    old_rows = [r for p in PRIOR.glob("stage_*/responses.jsonl") for r in jsonl(p)]
    old_by_id = {r["job_id"]: r for r in old_rows}
    assert len(legacy_rows) == 178 and all(r == old_by_id[r["job_id"]] for r in legacy_rows)
    legacy_raw_rows = jsonl(root / "legacy_evidence/raw_api_responses.jsonl")
    legacy_raw = {r["job_id"]: r["response"] for r in legacy_raw_rows}
    assert len(legacy_raw) == len(legacy_raw_rows) == 178
    assert set(legacy_raw) == {r["job_id"] for r in legacy_rows}
    old_plan = json.loads((root / "legacy_evidence/run_plan.json").read_text(encoding="utf-8"))
    for r in legacy_rows:
        response = legacy_raw[r["job_id"]]
        message = response["choices"][0]["message"]
        usage = response.get("usage") or {}
        reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", usage.get("reasoning_tokens"))
        assert reasoning is not None and reasoning == 0
        assert not any(message.get(k) for k in ["reasoning", "reasoning_content", "reasoning_details"])
        assert response["provider"] == old_plan["routes"][r["model"]]["provider_name"] == r["provider"]
        assert isinstance(message["content"], str) and message["content"] == r["response"]
    preflights = jsonl(root / "preflight.jsonl")
    new_raw = {r["job_id"]: r["response"] for r in jsonl(root / "raw_api_responses.jsonl")}
    assert len(preflights) == 4 and {p["model"] for p in preflights} == set(MODELS)
    for p in preflights:
        r = p["result"]
        response = new_raw[r["job_id"]]
        usage = response.get("usage") or {}
        reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", usage.get("reasoning_tokens"))
        assert p["status"] == "PASS" and r["status"] == "ok" and reasoning is not None and reasoning == 0
        assert response["provider"] == p["route"]["provider_name"]
        assert not any(response["choices"][0]["message"].get(k) for k in ["reasoning", "reasoning_content", "reasoning_details"])
        assert strict_plain_final(r["response"], "number") == "29"
    all_rows = {r["job_id"]: r for r in new_rows + legacy_rows}
    reqs = jsonl(root / "requests.jsonl") + jsonl(root / "legacy_evidence/requests.jsonl")
    request_by_job = {}
    for r in reqs:
        request_by_job[r["job_id"]] = r["payload"]
    positive_pairs, stable_cohorts, cohort_counts = 0, Counter(), Counter()
    flags = json.loads((OUTPUT / "selected_linguistic_review_notes.json").read_text(encoding="utf-8"))
    flagged = {w["world_id"]: w for w in flags["worlds"]}
    for wid, w in worlds.items():
        original = source_worlds[wid]
        assert w["source_world"] == original
        assert w["family"] == original["family"]
        cohort_counts[w["cohort"]] += 1
        assert w["control"]["answer_spec"] == w["trap"]["answer_spec"] == original["answer_spec"]
        if wid in rescue_ids:
            assert w["control_edited"] is True and w["cohort"] == "new_edited_chronological_control"
            assert w["control"]["question"] == rescue_controls[wid]["question"]
            assert w["trap"]["question"] == rescue_traps[wid, w["trap"]["revision"]]["question"]
        else:
            assert w["control_edited"] is False
            assert w["control"]["question"] == source_cases[wid, "control"]["question"]
            if wid in old_ids:
                assert w["cohort"] == "historical_original_control"
                assert w["trap"]["question"] == source_cases[wid, "trap"]["question"]
            else:
                assert w["cohort"] == "new_original_control"
                assert w["trap"]["question"] == frozen[wid, w["trap"]["revision"]]["question"]
        for role in ["control", "trap"]:
            c = cases[wid, role]
            assert c["question"] == w[role]["question"] and c["answer_spec"] == original["answer_spec"]
            assert c["cohort"] == w["cohort"] and c["control_edited"] == w["control_edited"]
            assert c["case_id"] == w["case_ids"][role]
        any_stable = False
        for e in w["evidence"]:
            c, t = all_rows[e["control_job_id"]], all_rows[e["trap_job_id"]]
            assert c["model"] == t["model"] == e["model"] and c["world_id"] == t["world_id"] == wid
            assert c["status"] == t["status"] == "ok" and c["role"] == "control" and t["role"] == "trap"
            spec = original["answer_spec"]
            for role, r, expected in [("control", c, spec["gold"]), ("trap", t, spec["lure"])]:
                assert r["finish_reason"] != "length"
                assert strict_plain_final(r["response"], spec["kind"]) == spec_value(expected, spec["kind"])
                assert e[role + "_response"] == r["response"]
                assert request_by_job[r["job_id"]]["messages"][1]["content"] == w[role]["question"]
                for field in ["utc", "provider", "off_evidence", "response_model", "finish_reason"]:
                    assert e[role + "_" + field] == r[field]
                ev = r["off_evidence"]
                assert "reasoning_tokens" in ev and ev["reasoning_tokens"] == 0 and not ev["trace_fields"] and not ev["visible_thinking_tags"]
            reps = e.get("additional_repeat_TSP", [None, None])
            if wid in old_ids:
                independent_reps = []
                for rep in [1, 2]:
                    cc = [r for r in legacy_rows if r["world_id"] == wid and r["model"] == e["model"] and r["role"] == "control" and r["replicate"] == rep]
                    tt = [r for r in legacy_rows if r["world_id"] == wid and r["model"] == e["model"] and r["role"] == "trap" and r["replicate"] == rep]
                    val = None
                    if cc and tt:
                        assert len(cc) == len(tt) == 1
                        try:
                            val = strict_plain_final(cc[0]["response"], spec["kind"]) == spec_value(spec["gold"], spec["kind"]) and strict_plain_final(tt[0]["response"], spec["kind"]) == spec_value(spec["lure"], spec["kind"])
                        except AssertionError:
                            val = False
                    independent_reps.append(val)
                assert reps == independent_reps
                assert e["newly_replicated"] is False
            assert e["strict_3_of_3"] == (reps == [True, True])
            any_stable |= e["strict_3_of_3"]
            positive_pairs += 1
        assert w["stable_3_of_3_any_model"] == any_stable
        stable_cohorts[w["cohort"]] += any_stable
        if wid in flagged:
            assert w["linguistic_review_notes"] == [flagged[wid]]
            assert cases[wid, "trap"]["linguistic_review_notes"] == [flagged[wid]]
            assert hashlib.sha256(w["trap"]["question"].encode()).hexdigest() == flagged[wid]["question_sha256"]
    assert cohort_counts == formal["cohort_counts"]
    families = Counter(w["family"] for w in worlds.values())
    assert families == formal["family_counts"] and set(families) == set(formal["families_present"])
    absent = sorted(set(source["families"]) - set(families))
    assert absent == ["base_rate", "finite_set_scope", "presupposition_entity_substitution", "sequential_percentage"]
    assert sum(stable_cohorts.values()) == formal["stable_3_of_3_any_model_worlds"] == 53
    assert stable_cohorts == {"historical_original_control": 5, "new_original_control": 42, "new_edited_chronological_control": 6}
    unresolved_path = ROOT / "experiments/assets/ct_or_clear_v04_20261115/unresolved_source_worlds.json"
    unresolved = json.loads(unresolved_path.read_text(encoding="utf-8"))
    unresolved_ids = {w["world_id"] for w in unresolved["worlds"]}
    assert len(unresolved_ids) == len(unresolved["worlds"]) == unresolved["unresolved_world_count"] == 606
    assert not unresolved_ids & expected_ids and unresolved_ids | expected_ids == set(source_worlds)
    for u in unresolved["worlds"]:
        coverage = {str(rev): len({(r["model"], r["case_id"]) for r in new_rows if r["world_id"] == u["world_id"] and r["role"] == "trap" and r["replicate"] == 0 and r["revision"] == rev and r["status"] == "ok" and r["grade"]["outcome"] in {"correct", "lure", "other_incorrect"}}) for rev in [1, 2, 3]}
        assert u["valid_semantic_answers_by_revision"] == coverage
        assert u["all_three_wording_edits_answered"] == all(coverage.values())
    assert sha(root / "legacy_evidence/run_plan.json") == sha(PRIOR / "run_plan.json")
    assert sha(root / "legacy_evidence/preflight.jsonl") == sha(PRIOR / "preflight.jsonl")
    receipt = {"status": "passed_final_formal_dataset", "formal_dataset_sha256": sha(formal_path), "source_bank_sha256": sha(SOURCE), "worlds": len(worlds), "cases": len(cases), "supporting_positive_model_world_pairs": positive_pairs, "cohort_counts": dict(cohort_counts), "stable_3_of_3_by_cohort": dict(stable_cohorts), "stable_3_of_3_worlds": sum(stable_cohorts.values()), "family_counts": dict(families), "absent_families": absent, "linguistic_flag_world_count": len(flagged), "unresolved_worlds": len(unresolved_ids), "unresolved_by_completion": dict(Counter(u["reason"] for u in unresolved["worlds"])), "legacy_original_rows_exactly_copied": len(legacy_rows), "legacy_raw_response_OFF_and_provider_recomputed": len(legacy_raw), "new_preflights_recomputed": len(preflights), "checks": ["All selected worlds independently match historical/new/rescue strict-positive union, no Qwen-only promotion", "Every supporting primary C/T regraded from actual response FINAL, same-model source, actual request text exactly matches formal C/T", "Control edit flags, unchanged gold/lure/source-world objects, exactly two formal cases per world", "All per-role UTC/provider/OFF metadata matches source records", "Three frozen round snapshots match the independently audited candidate banks", "Historical fixed evidence remains historical; new fixed repeats separately regraded", "All178copied legacy raw payloads independently show explicit0reasoning, no trace, correct provider and exact content", "All4new preflights independently regraded29withactualOFF/provider guard", "Eight linguistic flags hash-match actual queried trap text", "All 720 source worlds partition into114selected+606unresolved with actual per-revision coverage"], "scope": "Formal positivity-selected adaptive development dataset. No fresh holdout, unbiased trap rate, or causal SAE claim."}
    dump(OUTPUT / "final_formal_dataset_audit.json", receipt)
    return receipt


def prior_eligibility() -> dict:
    assert sha(SOURCE) == EXPECTED_SHA, "Frozen source has changed"
    bank = json.loads(SOURCE.read_text(encoding="utf-8"))
    worlds = {w["world_id"]: w for w in bank["worlds"]}
    cases = {c["case_id"]: c for c in bank["cases"]}
    assert len(worlds) == 720 and len(cases) == 5760
    rows = {}
    response_hashes = {}
    raw_count = 0
    for stage in ["stage_initial", "stage_holdout"]:
        path = PRIOR / stage / "responses.jsonl"
        response_hashes[str(path.relative_to(ROOT))] = sha(path)
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            raw_count += 1
            assert r["model"] in MODELS
            assert r["role"] in {"control", "trap"} and r["variant"] == 0
            c = cases[r["case_id"]]
            assert all(r[k] == c[k] for k in ["world_id", "family", "role", "variant"])
            assert r["status"] == "ok"
            off = r["off_evidence"]
            # Missing telemetry is never treated as zero.
            assert "reasoning_tokens" in off and off["reasoning_tokens"] == 0
            assert not off["trace_fields"] and off["visible_thinking_tags"] is False
            key = (r["world_id"], r["model"], r["role"])
            assert key not in rows, "Duplicate source primary response"
            rows[key] = r
    assert raw_count == len(rows) == 5760
    independent = {}
    regraded_positive_pairs = []
    counts = Counter()
    by_family = defaultdict(Counter)
    model_tsp = Counter()
    for wid, w in worlds.items():
        eligible_models, tsp_models = [], []
        for model in MODELS:
            c, t = (rows[wid, model, role] for role in ["control", "trap"])
            if c["grade"]["outcome"] == "correct":
                eligible_models.append(model)
                if t["grade"]["outcome"] == "lure":
                    tsp_models.append(model)
                    model_tsp[model] += 1
                    spec = w["answer_spec"]
                    assert strict_plain_final(c["response"], spec["kind"]) == spec_value(spec["gold"], spec["kind"])
                    assert strict_plain_final(t["response"], spec["kind"]) == spec_value(spec["lure"], spec["kind"])
                    regraded_positive_pairs.append({"world_id": wid, "model": model, "control_job_id": c["job_id"], "trap_job_id": t["job_id"]})
        status = "existing_frontier_TSP" if tsp_models else "adapt_eligible" if eligible_models else "no_original_control_correct"
        independent[wid] = {"status": status, "eligible_models": eligible_models, "existing_TSP_models": tsp_models}
        counts[status] += 1
        by_family[w["family"]][status] += 1
    supplied_path = ROOT / "results/ct_or_clear_adaptive_20261115/eligibility.json"
    supplied = json.loads(supplied_path.read_text(encoding="utf-8"))
    assert supplied["source_bank_sha256"] == EXPECTED_SHA
    assert supplied["all720_development_after_previous_exposure"] is True
    assert supplied["counts"] == counts
    assert supplied["by_family"] == by_family
    assert len(supplied["worlds"]) == 720
    for row in supplied["worlds"]:
        expected = independent[row["world_id"]]
        for field, value in expected.items():
            assert row[field] == value, (row["world_id"], field)
        assert row["target_priority"] == expected["eligible_models"]
    assert counts == {"adapt_eligible": 694, "existing_frontier_TSP": 18, "no_original_control_correct": 8}
    assert sum(model_tsp.values()) == 23
    return {
        "status": "passed",
        "method": "Independent regrouping of all 5,760 old frontier primary responses; no evaluation/generator imports.",
        "source_bank_sha256": EXPECTED_SHA,
        "eligibility_sha256": sha(supplied_path),
        "response_hashes": response_hashes,
        "primary_response_count": len(rows),
        "same_model_primary_pair_count": len(rows) // 2,
        "world_counts": dict(counts),
        "frontier_TSP_model_world_count": sum(model_tsp.values()),
        "frontier_TSP_by_model": dict(model_tsp),
        "positive_pairs_independently_regraded_from_plain_response_FINAL": regraded_positive_pairs,
        "world_counts_by_family": {k: dict(v) for k, v in by_family.items()},
        "checks": ["Frozen source byte hash matches", "Unique original source cases and response pairs", "All four frontier providers only; no Qwen promotion", "Explicit zero reasoning telemetry and no trace/tag in every included source response", "Same-model C-correct and designated T-lure", "All 23 positive pairs independently regraded from plain response FINAL; exact Fraction/entity/set comparison", "All 720 are exposed development data", "Eight worlds with no correct C remain excluded from trap-only search"],
        "limits": ["All 5,760 source grades and trace metadata were checked for consistency; only the 46 responses in 23 positive pairs were independently regraded from output text. Current provider availability is outside this offline check.", "Existing 18 TSP worlds are historical observations, not new candidate successes."]
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eligibility-only", action="store_true")
    parser.add_argument("--candidates", action="store_true")
    parser.add_argument("--candidate-bank", type=Path)
    parser.add_argument("--excluded-state", action="store_true")
    parser.add_argument("--control-rescue", action="store_true")
    parser.add_argument("--campaign", action="store_true")
    parser.add_argument("--formal", action="store_true")
    args = parser.parse_args()
    receipt = prior_eligibility()
    dump(OUTPUT / "eligibility_independent_audit.json", receipt)
    if args.candidates:
        candidates = candidate_audit(args.candidate_bank)
        print(json.dumps({"candidate_status": candidates["status"], "candidate_forms": candidates["candidate_forms"], "fact_span_total": candidates["fact_span_total"], "candidate_bank_sha256": candidates["candidate_bank_sha256"]}))
    if args.excluded_state:
        excluded = excluded_state_text_audit()
        print(json.dumps({"excluded_state_status": excluded["status"], "worlds_reviewed": excluded["worlds_reviewed"], "control_outcomes": excluded["control_outcomes"]}))
    if args.control_rescue:
        rescue = control_rescue_audit()
        print(json.dumps({"control_rescue_status": rescue["status"], "rescue_bank_sha256": rescue["rescue_bank_sha256"]}))
    if args.campaign:
        campaign = campaign_audit()
        print(json.dumps({k: campaign[k] for k in ["status", "actual_send_count", "charged_or_upper_USD", "strict_positive_model_world_revision_pairs", "strict_positive_unique_worlds"]}))
    if args.formal:
        formal = formal_dataset_audit()
        print(json.dumps({k: formal[k] for k in ["status", "formal_dataset_sha256", "worlds", "cases", "stable_3_of_3_worlds", "unresolved_worlds", "linguistic_flag_world_count"]}))
    print(json.dumps({"status": receipt["status"], "world_counts": receipt["world_counts"], "frontier_TSP_model_world_count": receipt["frontier_TSP_model_world_count"]}))


if __name__ == "__main__":
    main()
