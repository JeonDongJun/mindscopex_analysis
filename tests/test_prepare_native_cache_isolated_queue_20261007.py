import copy

import pytest

from scripts import prepare_native_cache_isolated_queue_20261007 as module


def proposal():
    return {"new_jobs": [{"id": "new", "config": "science.toml",
                          "analysis": [{"argv": [module.NATIVE_PYTHON, "audit.py",
                                                  "--analyze-run", "{run_dir}"],
                                        "timeout_seconds": 900}]}]}


def test_only_analysis_cache_transport_changes_and_original_is_untouched():
    old = proposal()
    before = copy.deepcopy(old)
    new = module.isolate(old)
    assert old == before
    item = new["new_jobs"][0]
    assert item["id"] == "new" and item["config"] == "science.toml"
    assert item["analysis"][0]["timeout_seconds"] == 900
    assert item["analysis"][0]["argv"] == [module.NATIVE_PYTHON, "-X",
        "pycache_prefix=" + module.CACHE, "audit.py", "--analyze-run", "{run_dir}"]
    assert (
        item["native_analysis_cache_isolation"]["original_analysis"]
        == before["new_jobs"][0]["analysis"]
    )


@pytest.mark.parametrize("value", [
    {}, {"jobs": []}, {"jobs": [{"analysis": []}]},
    {"jobs": [{"analysis": [{"argv": ["other_python", "audit.py", "--analyze-run"]}]}]},
    {"jobs": [{"analysis": [{"argv": [module.NATIVE_PYTHON, "-X", "foo", "--analyze-run"]}]}]},
])
def test_no_unscoped_or_ambiguous_command_changes(value):
    with pytest.raises(ValueError):
        module.isolate(value)
