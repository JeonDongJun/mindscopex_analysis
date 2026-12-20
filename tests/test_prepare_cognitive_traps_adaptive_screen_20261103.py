from __future__ import annotations

import copy
from collections import Counter

from scripts import prepare_cognitive_traps_adaptive_screen_20261103 as prepare


def test_four_rotations_preserve_meaning_and_cover_every_printed_position():
    original = {"case_id": "base", "scenario_id": "world", "pair_id": "world",
                "question": "A fixed question", "oracle": {"fixed": True},
                "options": {"A": "ten", "B": "twenty", "C": "thirty", "D": "forty"},
                "correct_answer": "B", "lure_answer": "D", "shortcut_answer": "D",
                "parent_english_case_id": "original_clean", "source_case_id": "korean_clean",
                "gold_semantic_value": "twenty", "lure_semantic_value": "forty"}
    before = copy.deepcopy(original)
    rows = prepare.rotations([original])
    assert original == before and len(rows) == 4
    assert len({r["case_id"] for r in rows}) == 4
    assert Counter(r["correct_answer"] for r in rows) == dict.fromkeys("ABCD", 1)
    for row in rows:
        assert row["options"][row["correct_answer"]] == "twenty"
        assert row["options"][row["lure_answer"]] == "forty"
        assert row["parent_english_case_id"] == "original_clean"
        assert row["source_case_id"] == "korean_clean"
        for old, new in row["option_rotation_map"].items():
            assert original["options"][old] == row["options"][new]
    assert rows[1]["options"] == {"A": "twenty", "B": "thirty", "C": "forty", "D": "ten"}
