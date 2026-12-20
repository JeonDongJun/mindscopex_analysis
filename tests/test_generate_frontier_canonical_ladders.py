from scripts.generate_frontier_canonical_ladders import (
    FAMILIES,
    _normalized_dataset,
    _source_seeds,
    generation_prompt,
    response_schema,
    validate_candidate,
)


def _candidate(family: str) -> dict[str, str]:
    return {
        "family": family,
        "variant_id": f"{family}_new_variant",
        "trap_question": (
            "This is a sufficiently long trap question with one decisive condition "
            "placed quietly near the middle of the familiar puzzle text?"
        ),
        "clean_question": (
            "This is a sufficiently long clean question that foregrounds the same "
            "decisive condition very clearly within the familiar puzzle text?"
        ),
        "derivation": (
            "The stated modified condition determines the requested answer by direct "
            "calculation and excludes the remembered result."
        ),
        "ambiguity_check": (
            "The strongest alternate reading is excluded because the same decisive "
            "condition appears explicitly in both questions."
        ),
        "proposer_model": "test/model",
    }


def test_response_schema_requires_exactly_one_candidate_per_family_count() -> None:
    schema = response_schema()["json_schema"]["schema"]["properties"]["candidates"]
    assert schema["minItems"] == len(FAMILIES)
    assert schema["maxItems"] == len(FAMILIES)


def test_response_schema_scales_with_selected_families_and_variants() -> None:
    schema = response_schema(
        ("months", "widgets"), variants_per_family=4
    )["json_schema"]["schema"]["properties"]["candidates"]
    assert schema["minItems"] == 8
    assert schema["maxItems"] == 8
    assert schema["items"]["properties"]["family"]["enum"] == ["months", "widgets"]


def test_generation_prompt_includes_optional_iteration_feedback() -> None:
    prompt = generation_prompt(
        {"race": _source_seeds()["race"]},
        guidance="Foreground the passed runner in the clean version.",
    )

    assert "ITERATION FEEDBACK" in prompt
    assert "Foreground the passed runner" in prompt


def test_valid_candidate_passes_local_checks() -> None:
    assert validate_candidate(_candidate("race"), _source_seeds()) == []


def test_normalized_dataset_creates_trap_clean_pairs() -> None:
    candidates = [_candidate("race")]
    dataset = _normalized_dataset(candidates, _source_seeds())
    assert dataset["screening_status"] == "unvalidated_candidate"
    assert [row["condition"] for row in dataset["cases"]] == ["trap", "clean"]
    assert dataset["cases"][0]["pair_id"] == dataset["cases"][1]["pair_id"]
