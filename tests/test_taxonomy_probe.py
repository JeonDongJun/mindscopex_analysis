from pathlib import Path

from mindscopex_analysis.taxonomy_probe import build_taxonomy_pairs, sample_taxonomy_pairs


DATA = Path(__file__).resolve().parents[1] / "src" / "mindscopex_analysis" / "data"


def test_taxonomy_pairs_keep_structure_and_domain_separate() -> None:
    pairs = build_taxonomy_pairs(DATA)
    assert len(pairs) == 318
    difference = next(pair for pair in pairs if pair.stratum == "quantity_difference")
    assert difference.primary_trap_structure == "relation_omission_or_reversal"
    assert difference.trap_question != difference.comparison_question
    assert len({pair.pair_id for pair in pairs}) == len(pairs)
    assert all(pair.status == "exploratory_only" for pair in pairs if pair.dataset == "goal_affordance_traps_v2")


def test_sampling_is_stable_and_bounded() -> None:
    pairs = build_taxonomy_pairs(DATA)
    first = sample_taxonomy_pairs(pairs, main_per_stratum=10, exploratory_per_stratum=4, seed=42)
    second = sample_taxonomy_pairs(pairs, main_per_stratum=10, exploratory_per_stratum=4, seed=42)
    assert first == second
    assert len(first) == 90
    assert sum(pair.status == "exploratory_only" for pair in first) == 20


def test_heldout_split_accepts_pair_rows() -> None:
    from experiments.jobs.taxonomy_sae_probe import _split, summarize_layer

    pairs = sample_taxonomy_pairs(
        build_taxonomy_pairs(DATA), main_per_stratum=4, exploratory_per_stratum=2, seed=42
    )
    rows = [
        {"pair": pair, "trap": {1: 2.0}, "comparison": {1: 0.0}}
        for pair in pairs
    ]
    fit, evaluate = _split(rows[:4], 42)
    assert len(fit) == len(evaluate) == 2
    summaries = summarize_layer(rows, 15, 42, 1)
    assert summaries
    assert all(row["eval_mean_delta"] == 2.0 for row in summaries)
