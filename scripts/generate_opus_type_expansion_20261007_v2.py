"""Explicit V2 adapter: preserve V1 paid proposals; recover descriptive metadata.

Only semantic_family's unnecessary snake-case restriction is replaced by a
bounded nonempty description check. Questions, facts, expressions, labels,
counterfactual, answer-blind review, and budget gates are never rewritten.
"""

from __future__ import annotations

import argparse
import ast
import copy
import importlib.util
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V1_PATH = ROOT / "scripts/generate_opus_type_expansion_20261007_v1.py"
V1_SHA = "f3d1ebcf54fb7270e55091e4e508d7070e9a124887cde3cc6d88024e2b058756"
V2_ID = "opus_type_expansion_20261007_v2"
SPEC = importlib.util.spec_from_file_location("_private_opus_expansion_v1", V1_PATH)
V1 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(V1)
if V1.sha_bytes(V1_PATH.read_bytes()) != V1_SHA:
    raise RuntimeError("Frozen_V1_source_identity_mismatch")


def semantic_description(value):
    if not isinstance(value, str) or not 4 <= len(value.strip()) <= 400:
        raise ValueError("Bounded_nonempty_semantic_family_description_required")
    if any(ord(character) < 32 for character in value):
        raise ValueError("Semantic_description_control_character_forbidden")
    return value


def clone_validator():
    """Change exactly one metadata predicate, not any oracle or factual gate."""
    tree = ast.parse(V1_PATH.read_text(encoding="utf-8"))
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "validate_candidate"
    )
    expected = ast.parse(
        'not ID.fullmatch(candidate["family_id"]) or '
        'not ID.fullmatch(candidate["semantic_family"])',
        mode="eval",
    ).body
    matches = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.If)
        and ast.dump(node.test, include_attributes=False)
        == ast.dump(expected, include_attributes=False)
    ]
    if len(matches) != 1:
        raise RuntimeError("Exactly_one_frozen_metadata_predicate_required")
    matches[0].test = ast.parse('not ID.fullmatch(candidate["family_id"])', mode="eval").body
    # Preserve the original source's future-annotations behavior.
    module = ast.Module(
        body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            function,
        ],
        type_ignores=[],
    )
    namespace = dict(V1.__dict__)
    exec(compile(ast.fix_missing_locations(module), str(__file__), "exec"), namespace)
    original_numeric_validator = namespace["validate_candidate"]

    def validate_candidate(candidate, target_type):
        semantic_description(candidate.get("semantic_family"))
        return original_numeric_validator(candidate, target_type)

    return validate_candidate


V1.validate_candidate = clone_validator()
ORIGINAL_REUSE = V1.parsed_call_or_reuse


def reuse_paid_v1_proposal(
    key, model, prompt, response_schema, label, directory, state, plan, checkpoint
):
    if label.endswith("_review") and state.get("accepted"):
        # Cached generation had its historical context; new blind review also
        # checks novelty against earlier accepted families without disclosing gold.
        prompt += "\nEARLIER ACCEPTED DEVELOPMENT FAMILIES TO CHECK FOR RULE DUPLICATION:\n"
        prompt += json.dumps(
            [
                {
                    "family_id": item["candidate"]["family_id"],
                    "primary_type": item["candidate"]["primary_type"],
                    "trap_question": item["candidate"]["trap_question"],
                }
                for item in state["accepted"]
            ],
            ensure_ascii=False,
        )
    migrated = [
        entry
        for entry in state["requests"]
        if entry.get("label") == label and entry.get("migrated_v1_paid_proposal")
    ]
    if not migrated:
        return ORIGINAL_REUSE(
            key, model, prompt, response_schema, label, directory, state, plan, checkpoint
        )
    if len(migrated) != 1 or not re.fullmatch(
        r"(relation|premise|role|familiar)_01_propose", label
    ):
        raise ValueError("Only_exact_initial_paid_proposal_reuse_allowed")
    entry = migrated[0]
    request_path, response_path = directory / entry["request"], directory / entry["response"]
    if (
        V1.sha_bytes(request_path.read_bytes()) != entry["request_sha256"]
        or V1.sha_bytes(response_path.read_bytes()) != entry["response_sha256"]
    ):
        raise ValueError("Migrated_raw_request_response_hash_mismatch")
    request = V1.read_json(request_path)["payload"]
    response = V1.read_json(response_path)["raw_response"]
    parsed = json.loads(V1.extract_content(response["choices"][0]["message"]))
    if (
        entry["status"] != "parsed"
        or entry["parsed"] != parsed
        or request["model"] != model
        or request["response_format"] != response_schema
    ):
        raise ValueError("Migrated_original_model_schema_or_raw_parse_mismatch")
    kind = label.split("_", 1)[0]
    if (
        len(parsed.get("candidates", [])) != 1
        or parsed["candidates"][0].get("primary_type") != kind
    ):
        raise ValueError("Migrated_exact_initial_type_and_single_family_required")
    # Previous accepted context can now differ. That is explicitly cached OLD
    # generation, never advertised as a new request under today's expanded context.
    state.setdefault("recovery_reuse_events", []).append(
        {
            "label": label,
            "reused_at": V1.utc_now(),
            "new_API_request": False,
            "original_request_sha256": entry["request_sha256"],
            "original_response_sha256": entry["response_sha256"],
            "original_prompt_sha256": V1.sha_bytes(request["messages"][1]["content"].encode()),
            "current_requested_prompt_sha256": V1.sha_bytes(prompt.encode()),
            "generation_context_changed": request["messages"][1]["content"] != prompt,
            "current_context_validity_requires_new_blind_review": True,
        }
    )
    V1.write_json(checkpoint, state)
    return parsed


V1.parsed_call_or_reuse = reuse_paid_v1_proposal
V1.DATASET_ID = V2_ID
V1.__file__ = __file__  # Plan explicitly binds the actual V2 entrypoint bytes.


def migrate_checkpoint(source_directory, options):
    """New audit only. Original V1 files/checkpoint and cost records stay unchanged."""
    source = Path(source_directory).resolve()
    destination = Path(options.audit_dir).resolve()
    if source == destination or destination.exists():
        raise ValueError("Recovery_requires_new_distinct_nonexistent_V2_audit_directory")
    old_checkpoint = source / "checkpoint.json"
    old = V1.read_json(old_checkpoint)
    if old["plan"].get("script_sha256") != V1_SHA:
        raise ValueError("Only_pinned_V1_checkpoint_can_be_recovered")
    if any(entry.get("status") == "in_flight" for entry in old["requests"]):
        raise ValueError("Original_V1_generation_still_in_flight")
    dry_options = copy.copy(options)
    dry_options.dry_run = True
    new_plan = V1.run(dry_options)["plan"]
    original_comparable = {
        key: value
        for key, value in old["plan"].items()
        if key not in {"dataset_id", "script_sha256"}
    }
    new_comparable = {
        key: value for key, value in new_plan.items() if key not in {"dataset_id", "script_sha256"}
    }
    if original_comparable != new_comparable:
        raise ValueError(
            "Recovery_must_preserve_original_models_references_prices_limits_and_budget"
        )
    validated = []
    for entry in old["requests"]:
        for kind in ("request", "response"):
            name = entry[kind]
            if not re.fullmatch(r"\d{3}_[a-z0-9_]+_(request|response)\.json", name):
                raise ValueError("Unsafe_original_artifact_basename")
            path = source / name
            raw = path.read_bytes()
            # Network-failure/in-flight records do not have terminal hashes: no
            # unverified failure artifact becomes a paid proposal reuse entry.
            expected = entry.get(f"{kind}_sha256")
            if expected and V1.sha_bytes(raw) != expected:
                raise ValueError("Original_terminal_artifact_hash_mismatch")
            validated.append((path, name, V1.sha_bytes(raw)))
        if entry.get("status") == "parsed":
            raw_response = V1.read_json(source / entry["response"])["raw_response"]
            parsed = json.loads(V1.extract_content(raw_response["choices"][0]["message"]))
            if parsed != entry["parsed"]:
                raise ValueError("Original_checkpoint_parse_disagrees_with_raw_response")
    destination.mkdir(parents=True, exist_ok=False)
    for path, name, _ in validated:
        shutil.copyfile(path, destination / name)
    shutil.copyfile(old_checkpoint, destination / "original_v1_checkpoint.json")
    shutil.copyfile(source / "source_snapshot.json", destination / "source_snapshot.json")
    state = copy.deepcopy(old)
    state["plan"] = new_plan
    metadata_rejections = [
        row
        for row in state["rejected"]
        if row.get("status") == "STRUCTURE_REJECT"
        and row.get("reasons") == ["Unsafe_family_identifier"]
        and isinstance(row.get("candidate", {}).get("family_id"), str)
        and V1.ID.fullmatch(row["candidate"]["family_id"])
    ]
    recovered_batches = {row["batch"] for row in metadata_rejections}
    state["original_v1_metadata_rejections"] = metadata_rejections
    state["rejected"] = [row for row in state["rejected"] if row not in metadata_rejections]
    state["completed_batches"] = [
        label for label in state["completed_batches"] if label not in recovered_batches
    ]
    for entry in state["requests"]:
        if (
            entry.get("status") == "parsed"
            and entry.get("label", "").removesuffix("_propose") in recovered_batches
            and entry["label"].endswith("_propose")
        ):
            entry["migrated_v1_paid_proposal"] = True
    state["v2_recovery"] = {
        "migrated_at": V1.utc_now(),
        "source_directory": str(source),
        "original_checkpoint_sha256": V1.sha_bytes(old_checkpoint.read_bytes()),
        "original_V1_script_sha256": V1_SHA,
        "V2_script_sha256": V1.sha_bytes(Path(__file__).read_bytes()),
        "modified_rule": "semantic_family: snake_case_ID -> bounded_nonempty_description_only",
        "modified_candidate_fields": [],
        "question_expression_or_answer_rewritten": False,
        "new_blind_review_context": (
            "also compares previous accepted question text, with gold withheld"
        ),
        "original_metadata_rejections_preserved": len(metadata_rejections),
        "carried_forward_request_count": old["request_count"],
        "carried_forward_reported_cost_usd": old["reported_cost_usd"],
        "carried_forward_budget_charged_usd": old["budget_charged_usd"],
        "source_artifacts": [{"name": name, "sha256": value} for _, name, value in validated],
    }
    V1.write_json(destination / "recovery_mapping.json", state["v2_recovery"])
    V1.write_json(destination / "checkpoint.json", state)


def parse_args(argv=None):
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument(
        "--recover-v1-audit", help="New V2 audit, exact paid V1 proposals, same total budget."
    )
    bridge, remaining = own.parse_known_args(argv)
    options = V1.parse_args(remaining)
    options.recover_v1_audit = bridge.recover_v1_audit
    return options


def run(options):
    if options.recover_v1_audit and not options.dry_run:
        migrate_checkpoint(options.recover_v1_audit, options)
        options.resume = True
    return V1.run(options)


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), ensure_ascii=False, indent=2))
