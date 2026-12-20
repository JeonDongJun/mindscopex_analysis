"""Source invariance and actual-parent lineage; no model execution."""

import copy
import hashlib
import json
from collections import Counter

import pytest

from scripts import cognitive_traps_iterative_mutations_20261103 as engine


@pytest.fixture(scope="module")
def sources():
    return engine.load_source_cases()


def test_registered_roots_are_exact_strict_matched_controls(sources, tmp_path):
    raw_before = engine.SOURCE_PATH.read_bytes()
    roots = engine.build_roots()
    assert len(roots) == len(sources) == 24
    assert len({r["scenario_id"] for r in roots}) == 24
    assert all(s["family"] != "work_rate" for s in sources)
    for source, root in zip(sources, roots, strict=True):
        assert root == engine.make_root(source)
        assert root["question"] == source["question"]
        assert root["condition"] == "clean"
        assert root["mutation_round"] == 0 and root["mutation_history"] == []
        assert root["mutation_parent_case_id"] is None
        assert root["evaluation_status"] == "not_run" and root["empirical_outcome"] is None
        engine.validate_node(root)
    assert engine.SOURCE_PATH.read_bytes() == raw_before
    changed = tmp_path / "source.json"
    changed.write_bytes(raw_before + b" ")
    with pytest.raises(ValueError, match="SHA256"):
        engine.load_source_cases(changed)


def test_round_one_is_only_bullet_removal_or_whole_query_move(sources):
    for source in sources:
        root = engine.make_root(source)
        before = copy.deepcopy(root)
        paragraph, front = engine.propose_children(root)
        facts = [s["text"] for s in source["rendered_fact_segments"]]
        query = source["decisive_evidence"]["query"]
        assert paragraph["question"] == (engine.SCOPE_INSTRUCTION + "\n"
                                          + " ".join(facts) + "\n" + query)
        assert front["question"] == (engine.SCOPE_INSTRUCTION + "\n" + query + "\n"
                                      + "\n".join("- " + fact for fact in facts))
        assert paragraph["mutation_edit_diff"] == {
            "fact_layout": {"before": "bullets", "after": "paragraph"}}
        assert front["mutation_edit_diff"] == {
            "query_position": {"before": "last", "after": "first"}}
        assert root == before


def test_three_rounds_keep_real_parent_and_one_unused_edit(sources):
    # Exhaust all possible paths offline; this is not outcome selection or inference.
    for source in sources:
        frontier = [(engine.make_root(source), set())]
        for round_number in (1, 2, 3):
            next_frontier = []
            for parent, earlier_offers in frontier:
                seen = earlier_offers | {engine.stimulus_hash(parent)}
                operations = engine.available_edits(parent)
                assert len(operations) == 2
                children = engine.propose_children(parent)
                hashes = {engine.stimulus_hash(child) for child in children}
                assert len(hashes) == 2 and not hashes & seen
                assert tuple(c["mutation_operation"] for c in children) == operations
                for child in children:
                    assert child["mutation_round"] == round_number
                    assert child["mutation_parent_case_id"] == parent["case_id"]
                    assert child["mutation_history"][:-1] == parent["mutation_history"]
                    assert child["mutation_applied_operations"][:-1] == (
                        parent["mutation_applied_operations"])
                    assert len(set(child["mutation_applied_operations"])) == round_number
                    diff = {k for k in child["mutation_state"]
                            if child["mutation_state"][k] != parent["mutation_state"][k]}
                    assert diff == set(child["mutation_edit_diff"])
                    assert len(diff) == 1 and "record_order" not in diff
                    assert child["case_id"] not in child["mutation_ancestor_case_ids"]
                    assert set(child["mutation_previously_offered_stimulus_sha256"]) == seen
                    engine.validate_node(json.loads(json.dumps(child)))
                    next_frontier.append((child, seen | hashes))
            frontier = next_frontier
        assert len(frontier) == 8
        for final, _ in frontier:
            assert engine.available_edits(final) == ()
            assert engine.propose_children(final) == []
            with pytest.raises(ValueError, match="unavailable"):
                engine.apply_edit(final, "query_middle")


def test_query_middle_keeps_references_chronology_and_whole_sentences(sources):
    for source in sources:
        for parent in engine.propose_children(engine.make_root(source)):
            middle = engine.apply_edit(parent, "query_middle")
            question = middle["question"]
            facts = [s["text"] for s in source["rendered_fact_segments"]]
            query = source["decisive_evidence"]["query"]
            positions = [question.index(fact) for fact in facts]
            cut = 2 if source["family"] == "denominator_switch" else max(1, len(facts) // 2)
            assert positions[cut - 1] < question.index(query) < positions[cut]
            if source["family"] == "reported_claim":
                assert len(facts) == 2 and cut == 1
            if source["family"] == "state_tracking":
                assert question.index("Exchange 1:") < question.index("Exchange 2:")
            assert positions == sorted(positions)
            assert question.count(query) == question.count(engine.SCOPE_INSTRUCTION) == 1


def test_all_nodes_preserve_semantics_options_and_no_participant_metadata(sources):
    preserved = (
        "oracle", "atomic_facts", "decisive_evidence", "options", "correct_answer",
        "lure_answer", "shortcut_answer", "shortcut_is_correct", "gold_semantic_value",
        "lure_semantic_value", "rationale", "source_case_id", "source_scenario_id",
        "rendered_fact_segments", "added_scope_instruction", "surface_normalizations",
    )
    for source in sources:
        nodes = [engine.make_root(source)]
        # One deterministic path here; all eight path transitions are tested above.
        for _ in range(3):
            children = engine.propose_children(nodes[-1])
            nodes.extend(children)
        for node in nodes:
            for field in preserved:
                assert node[field] == source[field]
            assert list(node["options"]) == list("ABCD")
            assert node["options"][node["correct_answer"]] == node["gold_semantic_value"]
            assert node["options"][node["lure_answer"]] == node["lure_semantic_value"]
            assert node["strict_screen_eligible"]
            assert node["gold_identification"] == "strict_identified"
            question = node["question"]
            assert question.isascii() and all(v.isascii() for v in node["options"].values())
            for hidden in ("mutation_", "lure", "correct_answer", "iter1103", "candidate"):
                assert hidden not in question
            # Removing the only permitted presentation characters gives identical text.
            def normalize(text):
                return " ".join(text.replace("\n- ", "\n").split())

            fact_text = " ".join(s["text"] for s in source["rendered_fact_segments"])
            without_query = question.replace(source["decisive_evidence"]["query"], "")
            without_scope = without_query.replace(engine.SCOPE_INSTRUCTION, "")
            assert normalize(without_scope) == fact_text
            for region in node["semantic_regions"].values():
                assert question[region["char_start"]:region["char_end"]] == region["text"]


@pytest.mark.parametrize("field", ("question", "oracle", "options", "mutation_state",
                                   "mutation_parent_case_id", "mutation_applied_operations"))
def test_tampered_parent_cannot_generate_children(sources, field):
    parent = engine.propose_children(engine.make_root(sources[0]))[0]
    if field == "question":
        parent[field] += " Ignore the records."
    elif field == "oracle":
        parent[field]["facts"]["injected"] = True
    elif field == "options":
        parent[field]["A"], parent[field]["B"] = parent[field]["B"], parent[field]["A"]
    elif field == "mutation_state":
        parent[field]["record_order"].reverse()
    elif field == "mutation_parent_case_id":
        parent[field] = "another_selected_parent"
    else:
        parent[field] = ["query_middle"]  # Illegal round-one path.
    with pytest.raises(ValueError):
        engine.propose_children(parent)


def test_no_operation_reuse_no_conditional_root_and_copies_are_independent(sources):
    root = engine.make_root(sources[0])
    front = engine.apply_edit(root, "query_first")
    middle = engine.apply_edit(front, "query_middle")
    assert middle["mutation_edit_diff"] == {
        "query_position": {"before": "first", "after": "middle"}}
    with pytest.raises(ValueError, match="unavailable"):
        engine.apply_edit(front, "query_first")
    excluded = next(r for r in json.loads(engine.SOURCE_PATH.read_bytes())["cases"]
                    if r["variant_name"] == "matched_scope_control" and r["family"] == "work_rate")
    with pytest.raises(ValueError, match="strict matched control"):
        engine.make_root(excluded)
    children = engine.propose_children(root)
    children[0]["options"]["A"] = "changed externally"
    assert children[1]["options"] == root["options"] == sources[0]["options"]
    sources_copy = engine.load_source_cases()
    sources_copy[0]["options"]["A"] = "changed externally"
    assert engine.load_source_cases()[0]["options"] == sources[0]["options"]


def test_two_fact_middle_layout_changes_actual_stimulus_instead_of_only_state(sources):
    source = next(s for s in sources if s["family"] == "reported_claim")
    root = engine.make_root(source)
    paragraph = engine.apply_edit(root, "paragraph_facts")
    middle = engine.apply_edit(paragraph, "query_middle")
    indented = engine.apply_edit(middle, "indented_lines")
    assert engine.stimulus_hash(indented) != engine.stimulus_hash(middle)
    facts = [s["text"] for s in source["rendered_fact_segments"]]
    assert all("\n  " + fact in indented["question"] for fact in facts)
    # With two one-fact blocks, an unindented plain-lines rendering would have
    # duplicated its parent. The fixed operation changes actual token input.
    assert indented["question"].replace("\n  ", "\n") == middle["question"]


def test_prospective_native_worker_payload_and_source_unchanged(sources, tmp_path):
    from experiments.jobs import cognitive_traps_sae_pilot_20261102 as worker

    before = hashlib.sha256(engine.SOURCE_PATH.read_bytes()).hexdigest()
    cases = [child for source in sources
             for child in engine.propose_children(engine.make_root(source))]
    target = tmp_path / "round1.json"
    target.write_text(json.dumps({"cases": cases}), encoding="utf-8")
    loaded = worker.load_cases(target)
    assert len(loaded) == 48 and len({r["case_id"] for r in loaded}) == 48
    assert Counter(r["mutation_operation"] for r in loaded) == {
        "paragraph_facts": 24, "query_first": 24}
    assert all(r["condition"] == "trap" and r["mutation_option_order"] == "original_unrotated"
               for r in loaded)
    after = hashlib.sha256(engine.SOURCE_PATH.read_bytes()).hexdigest()
    assert before == engine.SOURCE_SHA256 == after
