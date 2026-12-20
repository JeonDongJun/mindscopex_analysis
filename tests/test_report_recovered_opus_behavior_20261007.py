import ast
import copy

import pytest

from scripts.report_recovered_opus_behavior_20261007 import project_reader_function

SOURCE = """
def read_run(row, case):
    key = (case['case_id'], True)
    by_id = {case['case_id']: case}
    return all(same(row.get(field), value) for field, value in by_id[key[0]].items())
"""


def reader():
    namespace = {"same": lambda first, second: type(first) is type(second) and first == second}
    exec(compile(project_reader_function(SOURCE), "offline_fixture", "exec"), namespace)
    return namespace["read_run"]


def test_only_family_projected_and_originals_unchanged():
    case = {
        "case_id": "example",
        "family": "specific_story",
        "primary_type": "premise",
        "correct_answer": "10",
    }
    row = {**case, "family": "premise"}
    before = copy.deepcopy((row, case))
    assert reader()(row, case)
    assert (row, case) == before


@pytest.mark.parametrize(
    "field,value",
    [("family", "role"), ("correct_answer", "5"), ("case_id", "other"), ("primary_type", "role")],
)
def test_other_metadata_and_wrong_family_rejected(field, value):
    case = {
        "case_id": "example",
        "family": "specific_story",
        "primary_type": "premise",
        "correct_answer": "10",
    }
    row = {**case, "family": "premise", field: value}
    assert not reader()(row, case)


def test_transform_must_find_exactly_one_original_predicate():
    with pytest.raises(ValueError):
        project_reader_function("def read_run(): return True")
    with pytest.raises(ValueError):
        project_reader_function(
            SOURCE.replace("return all", "x = same(row.get(field), value)\n    return all")
        )
    assert (
        sum(isinstance(node, ast.IfExp) for node in ast.walk(project_reader_function(SOURCE))) == 1
    )
