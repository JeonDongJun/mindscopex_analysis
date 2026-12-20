"""Fresh POSITION FULL authority, sealed runtime42 and exact native dose audit."""

from __future__ import annotations

import copy
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.jobs import targeted_route_first_decode_strength as science  # noqa: E402
from scripts import prepare_targeted_route_decode_position_causal_20261007 as position  # noqa: E402

frozen = position.frozen
JOB_PATH = "experiments/jobs/targeted_route_first_decode_strength.py"
SCRIPT_PATH = "scripts/prepare_targeted_route_first_decode_strength_20261007.py"
SOURCE_RUN = "results/runs/20261007-053212_research_20261007_route_decode_position_0a398a54c687"
POSITION_JOB_SHA = "64fa60b7bd90049279bcd33a3b585b8293f948d97ea29da9d957b7d396b3676a"
POSITION_HELPER_SHA = "fc5bdea2ba785a4a618694e7573a986142fbdf808015b28aea0cccbbe9801d54"
SOURCE_CLOSURE = tuple(dict.fromkeys((JOB_PATH, SCRIPT_PATH, *position.SOURCE_CLOSURE)))
core, encoded, digest = position.core, position.encoded, position.digest
source_builder, base = position.source_builder, science.base
typed_equal, tensor_digest = position.typed_equal, position.tensor_digest
tensor_tree_equal = position.tensor_tree_equal
REQUIRED = position.REQUIRED
verify_identity = position.verify_identity


def verify_support(root=ROOT):
    position.verify_support(root)
    for path, sha in (
        (position.JOB_PATH, POSITION_JOB_SHA),
        (position.SCRIPT_PATH, POSITION_HELPER_SHA),
    ):
        if core.file_sha(Path(root) / path) != sha:
            raise ValueError("Frozen_first_later_POSITION_source_changed")


def read_source(run_dir=SOURCE_RUN, *, root=ROOT, checkpoint=None, plan=None, state=None):
    root = Path(root).resolve()
    run = source_builder.planner.repository_run(run_dir, root)
    if run != (root / SOURCE_RUN).resolve():
        raise ValueError("Only_predeclared_actual_POSITION_FULL")
    verify_support(root)
    proof = position.audit_run(run, root=root, checkpoint=checkpoint, plan=plan, state=state)
    if (
        proof.get("status") != "verified_FULL_fixed_K24_first_vs_later_decode_position_diagnostic"
        or proof.get("causal_protocol_gate") is not True
        or proof.get("FULL_all_member_hashes_verified") is not True
        or proof.get("unchanged_native_prefix_and_first_edit_input_verified") is not True
        or not typed_equal(proof.get("n_completed_generations"), 30)
    ):
        raise ValueError("Fresh_complete_POSITION_science_required")
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    old, anchors = position.load_inputs(config, root=root)
    values, hashes, receipt = frozen.verify_full_bundle(run, REQUIRED)
    rows = {r["case_id"]: r for r in values["baselines.json"]}
    events = values["trajectory_ledger.json"]
    references = [
        r for r in values["response_ledger.json"] if r["arm"].startswith("first_decode_only:")
    ]
    if len(rows) != 3 or len(references) != 12:
        raise ValueError("Three_baselines_and_12_actual_alpha125_first_decode_refs_required")
    initial = values["runtime.json"]["loaded_initial_weight_snapshot"]
    if (
        not typed_equal(initial, old["source_named_weight_snapshot"])
        or not typed_equal(initial, values["runtime.json"]["final_weight_snapshot"])
        or values["runtime.json"]["restoration"].get("passed") is not True
    ):
        raise ValueError("Source_actual_whole_named_native_restoration_required")
    current = copy.deepcopy(anchors)
    source = {
        "run_directory": SOURCE_RUN,
        "run_name": old["run_name"],
        "archive_sha256": receipt["archive_sha256"],
        "config_sha256": core.file_sha(run / "config.toml"),
        "source_zip_sha256": core.file_sha(run / "source.zip"),
        "artifact_file_sha256": hashes,
        "scientific_proof_sha256": digest(encoded(proof)),
        "source_actual_generated_conditions": 30,
        "source_condition_slots": 30,
        "source_aliases": 0,
        "source_new_generations": 0,
        "baseline_trajectory_events_by_case": {
            cid: copy.deepcopy(events[r["condition_key"]]) for cid, r in rows.items()
        },
        "all_decode_reference_rows": old["source_run"]["all_decode_reference_rows"],
        "all_decode_reference_new_generations": 0,
        "alpha125_first_decode_reference_rows": references,
        "alpha125_first_decode_reference_events": {
            r["condition_key"]: copy.deepcopy(events[r["condition_key"]]) for r in references
        },
        "alpha125_reference_new_generations": 0,
        "alpha125_reference_source_fresh_FULL_head_and_physical_proof": True,
    }
    return (
        old["source_asset"],
        current,
        rows,
        old["bank"],
        initial,
        source,
        old["old_prefill_references"],
    )


_BOUND = {
    **vars(frozen),
    "ROOT": ROOT,
    "science": science,
    "JOB_PATH": JOB_PATH,
    "SCRIPT_PATH": SCRIPT_PATH,
    "SOURCE_RUN": SOURCE_RUN,
    "SOURCE_CLOSURE": SOURCE_CLOSURE,
    "verify_support": verify_support,
    "read_source": read_source,
}
for _name in ("recipe_asset", "validate_asset", "config_for", "build_inputs", "audit_run"):
    science.bind_body(frozen, _name, _BOUND, counts=True)
for _name in ("load_inputs", "verify_source_link", "check_logits", "main"):
    _BOUND[_name] = science.clone(getattr(frozen, _name), _BOUND)
_RECIPE, _VALIDATE, _CONFIG = (_BOUND[n] for n in ("recipe_asset", "validate_asset", "config_for"))


def recipe_asset(*args, **kwargs):
    return {
        **_RECIPE(*args, **kwargs),
        "prespecified_alpha_grid": list(science.GRID),
        "new_alpha_conditions": list(science.NEW_ALPHAS),
        "archived_alpha125_condition_slots": 12,
        "alpha125_reference_new_generations": 0,
        "dose_selection_or_transfer_authority_granted": False,
        "alpha_semantics": (
            "fraction_of_selected_positive_decoder_contribution_subtracted_"
            "not_reencoded_feature_off"
        ),
    }


def validate_asset(asset, anchors, *, root=ROOT):
    _VALIDATE(asset, anchors, root=root)
    if (
        not typed_equal(asset.get("prespecified_alpha_grid"), list(science.GRID))
        or not typed_equal(asset.get("new_alpha_conditions"), list(science.NEW_ALPHAS))
        or not typed_equal(asset.get("archived_alpha125_condition_slots"), 12)
        or not typed_equal(asset.get("alpha125_reference_new_generations"), 0)
        or asset.get("dose_selection_or_transfer_authority_granted") is not False
    ):
        raise ValueError("Closed_prespecified_contribution_curve_no_dose_selection")
    source = asset["source_run"]
    references = source["alpha125_first_decode_reference_rows"]
    wanted = {
        c["case_id"] + ":first_decode_only:" + arm
        for c in asset["cases"]
        for arm in ("K24", *("RD_" + str(s) for s in science.SEEDS))
    }
    if (
        source.get("run_directory") != SOURCE_RUN
        or source.get("alpha125_reference_source_fresh_FULL_head_and_physical_proof") is not True
        or not typed_equal(source.get("alpha125_reference_new_generations"), 0)
        or len(references) != 12
        or {r["condition_key"] for r in references} != wanted
        or set(source.get("alpha125_first_decode_reference_events", {})) != wanted
    ):
        raise ValueError("Exact_12_archived_first_decode_native_head_state_references")
    for r in references:
        key = r["condition_key"]
        events = source["alpha125_first_decode_reference_events"][key]
        science.validate_trajectory_tokens(r, events)
        if r["evaluation_role"] != science.position.ROLE:
            raise ValueError("Original_archived_ROLE_and_complete_chain_preserved")
        for event in events:
            if any(
                not isinstance(event.get(k), str) or len(event[k]) != 64
                for k in ("h0_sha256", "post_sha256", "head_input_sha256", "raw_head_logits_sha256")
            ):
                raise ValueError("Fresh_FULL_archived_native_head_and_physical_SHA_required")
    return asset, anchors


def config_for(asset, asset_path, raw, anchor_path, anchor_raw):
    config = _CONFIG(asset, asset_path, raw, anchor_path, anchor_raw)
    config["causal"].update(
        stage="first_actual_decode_prespecified_contribution_strength_curve",
        alpha_grid=list(science.GRID),
        new_alphas=list(science.NEW_ALPHAS),
        alpha125_reference_new_generations=0,
        dose_selection_allowed=False,
        scalar_alpha_field_scope="archived_reference_only_not_new_arms",
    )
    return config


def verify_baseline(row, events, tensors, asset, anchors):
    position.verify_baseline(row, events, tensors, asset, anchors)
    # The current recipient before the first edit is the exact original alpha1.25
    # recipient. Edited heads are archived actual audited heads, not fabricated reruns.
    cid = row["case_id"]
    for reference in asset["source_run"]["alpha125_first_decode_reference_rows"]:
        if reference["case_id"] != cid:
            continue
        saved = asset["source_run"]["alpha125_first_decode_reference_events"][
            reference["condition_key"]
        ]
        for field, sha in (
            ("h0", "h0_sha256"),
            ("post", "post_sha256"),
            ("head_input", "head_input_sha256"),
            ("raw_head_logits", "raw_head_logits_sha256"),
        ):
            if tensor_digest(tensors[0][field]) != saved[0][sha]:
                raise ValueError(
                    "Current_native_unedited_prefill_matches_archived_alpha125_head_required"
                )
        if (
            len(saved) > 1
            and len(tensors) > 1
            and tensor_digest(tensors[1]["h0"]) != saved[1]["h0_sha256"]
        ):
            raise ValueError("Current_first_decode_recipient_matches_archived_alpha125_own_h0")
    return True


_BOUND.update(
    recipe_asset=recipe_asset,
    validate_asset=validate_asset,
    config_for=config_for,
    verify_baseline=verify_baseline,
    verify_identity=position.verify_identity,
)
load_inputs, verify_source_link = (_BOUND[n] for n in ("load_inputs", "verify_source_link"))
_BUILD, _AUDIT = _BOUND["build_inputs"], _BOUND["audit_run"]


def build_inputs(*, source_run=SOURCE_RUN, root=ROOT, checkpoint=None, plan=None, state=None):
    files, jobs, status = _BUILD(
        source_run=source_run, root=root, checkpoint=checkpoint, plan=plan, state=state
    )
    for job in jobs:
        job.update(
            min_remaining_seconds=900,
            archived_alpha125_conditions=12,
            archived_alpha125_new_generations=0,
            prespecified_alpha_grid=list(science.GRID),
        )
        argv = job["analysis"][0]["argv"]
        argv[1:1] = [
            "-X",
            "pycache_prefix=/home/jdj98/mindscopex_supervision/targeted_validation_20261007/cpu_pycache",
        ]
    return files, jobs, {**status, "status": "frozen_first_decode_42_plus_12_archived_curve"}


def audit_run(run_dir, *, root=ROOT, checkpoint=None, plan=None, state=None):
    result = _AUDIT(run_dir, root=root, checkpoint=checkpoint, plan=plan, state=state)
    run = source_builder.planner.repository_run(run_dir, Path(root).resolve())
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    asset, anchors = load_inputs(config, root=root)
    values, _, _ = frozen.verify_full_bundle(run, REQUIRED)
    states = frozen.torch.load(
        run / "artifacts/trajectory_states.pt", map_location="cpu", weights_only=True
    )
    lookup = {(r["case_id"], r["arm"]): r for r in values["response_ledger.json"]}
    for row in values["response_ledger.json"]:
        baseline = lookup[row["case_id"], "baseline"]
        key, basekey = row["condition_key"], baseline["condition_key"]
        if not tensor_tree_equal(states[key][0], states[basekey][0]):
            raise ValueError("All_new_doses_preserve_native_prefill_and_first_generated_token")
        if row["generated_token_ids"][0] != baseline["generated_token_ids"][0]:
            raise ValueError("Native_unedited_first_generated_token_changed")
        if len(states[key]) > 1 and not frozen.torch.equal(
            states[key][1]["h0"], states[basekey][1]["h0"]
        ):
            raise ValueError("Every_dose_same_own_actual_first_decode_recipient")
        if row["arm"] not in ("baseline", "identity") and len(states[key]) > 1:
            arm = row["arm"].split(":")[1]
            reference_key = row["case_id"] + ":first_decode_only:" + arm
            expected = asset["source_run"]["alpha125_first_decode_reference_events"][reference_key][
                1
            ]
            actual = values["trajectory_ledger.json"][key][1]
            if (
                actual["control_geometry"].get("zero_generation_alpha125_post_sha256")
                != expected["post_sha256"]
            ):
                raise ValueError("Current_own_state_alpha125_physical_post_not_archived_exact")
    return {
        **result,
        "status": "verified_FULL_fixed_K24_first_decode_contribution_strength_curve",
        "archived_alpha125_reference_conditions": 12,
        "archived_alpha125_new_generations": 0,
        "prespecified_alpha_grid": list(science.GRID),
        "native_first_generated_token_and_recipient_identity_verified": True,
        "zero_replay_alpha125_actual_physical_and_archived_native_head_proof": True,
        "strength_selected": False,
        "transfer_authority_granted": False,
    }


_BOUND.update(build_inputs=build_inputs, audit_run=audit_run)
main = _BOUND["main"]


if __name__ == "__main__":
    main()
