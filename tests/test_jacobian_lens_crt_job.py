from __future__ import annotations

from pathlib import Path

from experiments.jobs.jacobian_lens_crt import JLENS_UPSTREAM_COMMIT, _int_list
from experiments.runners.config import load_toml

ROOT = Path(__file__).resolve().parents[1]


def test_j_lens_configs_use_external_hagendorff_dataset() -> None:
    for name in (
        "hagendorff_j_lens_smoke_2b.toml",
        "hagendorff_j_lens_pilot_2b.toml",
        "hagendorff_j_lens_micro_27b.toml",
        "hagendorff_j_lens_pilot_27b.toml",
        "hagendorff_j_lens_pilot_9b.toml",
        "hagendorff_j_lens_pilot_35b_a3b.toml",
    ):
        config = load_toml(ROOT / "experiments" / "configs" / name)
        assert config["run"]["job"] == "jacobian_lens_crt"
        assert config["dataset"]["id"] == "hagendorff_crt"
        assert config["prompt"]["enable_thinking"] is False
        assert config["lens"]["fit_prompt_format"] == "plain_control"
        if "pilot" in name:
            assert config["lens"].get("keep_lens_artifact") is False
        assert set(config["dataset"]["families"]) == {
            "crt_difference",
            "crt_rate",
            "crt_growth",
        }


def test_j_lens_upstream_is_pinned() -> None:
    assert len(JLENS_UPSTREAM_COMMIT) == 40
    assert _int_list([1, 3, 5], field="source_layers") == (1, 3, 5)
