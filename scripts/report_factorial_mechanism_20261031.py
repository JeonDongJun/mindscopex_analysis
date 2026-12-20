"""Independent FULL/native audits and restrained factorial-cue progress reports.

Exploratory promotion is deliberately weaker than final generalization evidence.
Every scientific effect remains linked to a verified source/archive/physical edit.
"""

from __future__ import annotations

import hashlib
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
FROZEN_REPORT = ROOT / "scripts/report_weekend_mechanism_20261024.py"
FROZEN_REPORT_SHA = "28f344fbcb10a35f759db1e2887619f8550cea5efcd2106015e314b368827240"
EXTRA_INDIRECT = {
    "experiments/jobs/lure_mechanism_search_v2_20261024.py": (
        "da21199605d8857d7a2e6a4c3a19ecc6e1a7b72b33ec7d4c4071eaff5fd2d70c"
    ),
    "scripts/prepare_weekend_mechanism_dataset_20261024.py": (
        "fe12a3c9abf324ae7c2b34372d8271c480ccf7824a7c4dfc77640dd92f9d48c3"
    ),
}


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError("Exact_frozen_report_adaptation_point_required")
    return source.replace(old, new)


def load_private_reporter():
    raw = FROZEN_REPORT.read_bytes()
    if hashlib.sha256(raw).hexdigest() != FROZEN_REPORT_SHA:
        raise ValueError("Frozen_Oct24_reporter_source_changed")
    source = raw.decode("utf-8")
    for old, new in (
        ("lure_mechanism_search_v2_20261024", "lure_mechanism_factorial_v3_20261031"),
        (
            "prepare_weekend_mechanism_dataset_20261024",
            "prepare_factorial_mechanism_dataset_20261031",
        ),
        ("weekend_mechanism_20261024", "factorial_mechanism_20261031"),
        ("research_20261024_weekend_c", "research_20261031_factorial_c"),
    ):
        source = source.replace(old, new)
    source = replace_once(
        source,
        "        expected_indirect = {v1_path: FROZEN_V1_SHA256, constructor: CONSTRUCTOR_SHA256}",
        "        expected_indirect = {v1_path: FROZEN_V1_SHA256, "
        "constructor: CONSTRUCTOR_SHA256, **EXTRA_INDIRECT}\n"
        "        for relative, expected in EXTRA_INDIRECT.items():\n"
        "            require(zipped.namelist().count(relative) == 1 "
        "and engine.sha_bytes(zipped.read(relative)) == expected "
        "and engine.legacy.previous.sha_file(root / relative) == expected, "
        "'Actual_uploaded_frozen_v2_dependency_required')",
    )
    source = replace_once(
        source,
        "    fit_pairs = [\n"
        '        p for p in diagnostic.get("selected_behavior_pairs", []) '
        'if p["trap_id"] in informative\n'
        "    ]",
        "    fit_pairs = validate_feature_fit_pairs(diagnostic, cases, baseline, phase)",
    )
    source = replace_once(
        source,
        '        and all(engine.finite(p["score"]) and p["score"] > 0 for p in pool),',
        '        and all(engine.finite(p["score"]) and p["score"] > 0\n'
        '                and type(p.get("positive_world_support")) is int\n'
        '                and p["positive_world_support"] >= 2 for p in pool),',
    )
    source = source.replace(
        "Fixed_81_CONFIRM_subset_required", "All_162_factorial_CONFIRM_required"
    )
    source = replace_once(
        source,
        '                -r["DISC_net_gain"],\n                r["DISC_harms"],',
        '                -r["DISC_designated_lure_repairs"],\n'
        '                -r["DISC_net_gain"],\n                r["DISC_harms"],',
    )
    module = types.ModuleType("_factorial_reporter_private")
    module.__file__ = __file__
    module.EXTRA_INDIRECT = EXTRA_INDIRECT
    exec(compile(source, str(FROZEN_REPORT), "exec"), module.__dict__)
    # Only this private engine sees the 324-question factorial cohort contract.
    module._adapted_source = module.compile_private_adapter(
        module._adapted_source,
        'len(cases) == 216\n            and Counter(c["split"] for c in cases) '
        '== {"DISC": 54, "CONFIRM": 162}',
        'len(cases) == 324\n            and Counter(c["split"] for c in cases) '
        '== {"DISC": 162, "CONFIRM": 162}',
    )
    module._adapted_native = module.compile_private_adapter(
        module._adapted_native,
        'require(len(planned_confirm) == 81, "Prespecified_81_CONFIRM_SAE_cases_required")',
        'require(len(planned_confirm) == 162, "All_162_factorial_CONFIRM_cases_required")',
    )
    module.engine.verify_source = module.verify_source
    module.engine.verify_native_rows = module._adapted_native
    return module


private = load_private_reporter()


def validate_feature_fit_pairs(diagnostic, cases, baseline, phase):
    pairs = diagnostic.get("feature_fit_behavior_pairs", [])
    private.require(isinstance(pairs, list) and len(pairs) <= 81, "Bounded_81_actual_fit_pairs")
    lookup = {c["case_id"]: c for c in cases}
    ids = set()
    for pair in pairs:
        trap, clean = lookup[pair["trap_id"]], lookup[pair["clean_id"]]
        private.require(
            phase == "mechanism_discovery"
            and trap["split"] == clean["split"] == "DISC"
            and trap["condition"] == "trap"
            and clean["condition"] == "clean"
            and trap["pair_id"] == clean["pair_id"] == pair["pair_id"]
            and trap.get("factorial_cue_relation") == "conflict"
            and trap["correct_answer"] == clean["correct_answer"]
            and trap["semantic_lineage"] == clean["semantic_lineage"] == pair["family"]
            and baseline[trap["case_id"]].get("answer_label") == "lure"
            and baseline[trap["case_id"]].get("valid_complete_answer") is True
            and baseline[clean["case_id"]].get("answer_label") == "correct"
            and baseline[clean["case_id"]].get("valid_complete_answer") is True,
            "Every_feature_fit_pair_must_be_actual_DISC_cue_conflict_lure_clean_correct",
        )
        private.require(pair["pair_id"] not in ids, "Unique_feature_fit_pairs_required")
        ids.add(pair["pair_id"])
        private.exact(
            pair.get("world_id"),
            trap.get("world_id", pair["pair_id"]),
            "Actual_world_identity_for_feature_support_required",
        )
    private.exact(
        diagnostic.get("feature_fit_pair_count", 0), len(pairs), "Exact_feature_fit_pair_count"
    )
    return pairs


private.validate_feature_fit_pairs = validate_feature_fit_pairs
_new_audit = private.audit_run
_old_disc_support = private.disc_behavior_support
_old_candidate_score = private.candidate_score


def candidate_score(candidate, rows, baseline):
    score = _old_candidate_score(candidate, rows, baseline)
    lure = sum(
        bool(r["repair"])
        and baseline[r["case_id"]].get("answer_label") == "lure"
        and baseline[r["case_id"]].get("valid_complete_answer") is True
        and baseline[r["case_id"]].get("factorial_cue_relation") == "conflict"
        for r in rows
        if r.get("condition") == "trap"
    )
    trap = sum(
        bool(r["repair"]) and baseline[r["case_id"]].get("factorial_cue_relation") == "conflict"
        for r in rows
        if r.get("condition") == "trap"
    )
    score.update(
        DISC_raw_net_gain=score["DISC_repairs"] - score["DISC_harms"],
        DISC_net_gain=lure - score["DISC_harms"],
        DISC_designated_lure_repairs=lure,
        DISC_trap_repairs=trap,
        DISC_OTHER_repairs=trap - lure,
        eligible=lure > score["DISC_harms"] and score["DISC_clean_harms"] == 0,
    )
    return score


def disc_behavior_support(behavior):
    conflict_ids = {
        r["pair_id"]
        for r in behavior
        if r.get("split") == "DISC"
        and r.get("condition") == "trap"
        and r.get("factorial_cue_relation") == "conflict"
    }
    selected = [r for r in behavior if r.get("split") != "DISC" or r["pair_id"] in conflict_ids]
    support = _old_disc_support(selected)
    support["all_DISC_pairs_including_aligned_diagnostics"] = len(
        {r["pair_id"] for r in behavior if r.get("split") == "DISC"}
    )
    support["scope"] = "actual_cue_conflict_DISC_pairs_only"
    return support


def audit_run(run_dir, *, root=ROOT, seen=(), _memo=None):
    """Old fixed-policy origins retain their own immutable Oct24 audit protocol."""
    import tomllib

    path = Path(run_dir)
    path = path if path.is_absolute() else Path(root) / path
    try:
        config = tomllib.loads((path / "config.toml").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return _new_audit(run_dir, root=root, seen=seen, _memo=_memo)
    if config.get("run", {}).get("job") == "lure_mechanism_search_v2_20261024":
        from scripts import report_weekend_mechanism_20261024 as historical

        return historical.audit_run(run_dir, root=root, seen=seen, _memo=_memo)
    checked = _new_audit(run_dir, root=root, seen=seen, _memo=_memo)
    if checked.get("verified"):
        behavior = checked["phase_ledgers"]["behavior"]
        trap = [r for r in behavior if r.get("split") == "CONFIRM" and actual_conflict_trap(r)]
        checked["CONFIRM_trap_baseline_validity"] = {
            "cases": len(trap),
            "valid_correct": sum(
                r.get("valid_complete_answer") is True and r.get("answer_label") == "correct"
                for r in trap
            ),
            "valid_lure": sum(
                r.get("valid_complete_answer") is True and r.get("answer_label") == "lure"
                for r in trap
            ),
            "valid_OTHER": sum(
                r.get("valid_complete_answer") is True and r.get("answer_label") == "other"
                for r in trap
            ),
            "format_or_truncation": sum(r.get("valid_complete_answer") is not True for r in trap),
            "scope": "CONFIRM_actual_cue_conflict_trap_only",
        }
    return checked


def actual_conflict_trap(row):
    return row.get("condition") == "trap" and row.get("factorial_cue_relation") == "conflict"


def gate_policy(entry):
    """Final strong criterion and inexpensive replication nomination are separate."""
    if not entry.get("verified") or not entry.get("selected_policy", {}).get("candidates"):
        return None
    candidate = entry["selected_policy"]["candidates"][0]
    baseline = {r["case_id"]: r for r in entry["phase_ledgers"]["behavior"]}
    rows = [
        r
        for r in entry["phase_ledgers"]["interventions"]
        if r.get("candidate_id") == candidate["candidate_id"] and r.get("split") == "CONFIRM"
    ]
    primary, reverse = private.primary_arms(candidate)
    fixed = [r for r in rows if r.get("arm") == primary and r.get("status") == "available"]
    keys = {(r["case_id"], r["arm"], r.get("random_direction_seed", 0)): r for r in rows}
    control_specs = [("random_direction", s) for s in (19101, 19102, 19103)]
    control_specs += [("random_SAE_feature", 0)]
    matched = []
    for row in fixed:
        norm = row.get("actual_BF16_edit_l2", 0)
        controls = [keys.get((row["case_id"], arm, seed)) for arm, seed in control_specs]
        if norm > 0 and all(
            r
            and r.get("status") == "available"
            and r.get("actual_BF16_edit_l2", 0) > 0
            and abs(r["actual_BF16_edit_l2"] - norm) / norm <= 0.02
            for r in controls
        ):
            matched.append(row)

    def trap_repair(row):
        before = baseline[row["case_id"]]
        return (
            actual_conflict_trap(before)
            and before.get("answer_label") == "lure"
            and before.get("valid_complete_answer") is True
            and bool(row.get("repair"))
        )

    def score(row):
        return int(trap_repair(row)) - int(bool(row.get("harm")))

    true_repairs = [r for r in fixed if trap_repair(r)]
    matched_repairs = [r for r in matched if trap_repair(r)]
    net = sum(score(r) for r in fixed)
    matched_net = sum(score(r) for r in matched)
    control_nets = [
        sum(score(keys[(r["case_id"], arm, seed)]) for r in matched) for arm, seed in control_specs
    ]
    new_repairs = [
        r
        for r in matched_repairs
        if r.get("new_rule_relative_to_this_fit_dataset") is True
        and r["semantic_lineage"] not in set(candidate.get("families", []))
    ]
    worlds = {private.engine.world_id(r) for r in new_repairs}
    rules = {r["semantic_lineage"] for r in new_repairs}
    golds = {r["correct_answer"] for r in new_repairs}
    cf_harms = sum(bool(r.get("harm")) for r in fixed if r.get("condition") == "counterfactual")
    ordinary_harms = sum(bool(r.get("harm")) for r in fixed if r.get("condition") == "ordinary")
    better = bool(matched_repairs) and matched_net > max(control_nets, default=0)
    exploratory = bool(true_repairs) and net > 0 and better and not cf_harms and not ordinary_harms
    strong = exploratory and len(worlds) >= 3 and len(rules) >= 2 and len(golds) >= 3
    return {
        "model_id": entry["model_id"],
        "candidate_id": candidate["candidate_id"],
        "eligible": strong,
        "exploratory_replication_eligible": exploratory,
        "replication_candidate": exploratory,
        "evidence_level": "cross_rule_operational_signal"
        if strong
        else "local_signal_requires_fresh_replication"
        if exploratory
        else "not_supported",
        "gate_version": "factorial_v3_actual_conflict_lure",
        "policy_kind": candidate["kind"],
        "primary_arm": primary,
        "reverse_arm": reverse,
        "operational_gate_not_universal_proof": True,
        "trap_error_opportunities": sum(
            actual_conflict_trap(baseline[r["case_id"]])
            and baseline[r["case_id"]].get("answer_label") == "lure"
            and baseline[r["case_id"]].get("valid_complete_answer") is True
            for r in fixed
        ),
        "repairs": sum(bool(r.get("repair")) for r in fixed),
        "designated_lure_repairs": len(true_repairs),
        "OTHER_valid_repairs": sum(
            bool(r.get("repair")) and baseline[r["case_id"]].get("answer_label") == "other"
            for r in fixed
        ),
        "harms": sum(bool(r.get("harm")) for r in fixed),
        "net_correct_gain": net,
        "actual_conflict_trap_harms": sum(
            bool(r.get("harm")) for r in fixed if actual_conflict_trap(baseline[r["case_id"]])
        ),
        "raw_net_correct_gain": sum(bool(r.get("repair")) - bool(r.get("harm")) for r in fixed),
        "matched_control_cases": len(matched),
        "matched_net_gain": matched_net,
        "best_RD_samecase_net_gain": max(control_nets[:3], default=0),
        "matched_SAE_control_net_gain": control_nets[-1] if control_nets else 0,
        "designated_lure_repaired_worlds": len(worlds),
        "designated_lure_improved_new_rules": sorted(rules),
        "designated_lure_repaired_gold_labels": sorted(golds),
        "new_rule_repaired_worlds": len(worlds),
        "improved_new_rules": sorted(rules),
        "repaired_gold_labels": sorted(golds),
        "counterfactual_harms": cf_harms,
        "ordinary_harms": ordinary_harms,
        "counterfactual_conflict_lure_repairs": sum(
            bool(r.get("repair"))
            and baseline[r["case_id"]].get("condition") == "counterfactual"
            and baseline[r["case_id"]].get("factorial_cue_relation") == "conflict"
            and baseline[r["case_id"]].get("answer_label") == "lure"
            and baseline[r["case_id"]].get("valid_complete_answer") is True
            for r in fixed
        ),
        "aligned_cue_original_correct_harms": sum(
            bool(r.get("harm"))
            and baseline[r["case_id"]].get("factorial_cue_relation") == "aligned"
            for r in fixed
        ),
        "factorial_cell_metrics": {
            condition + "_" + relation: {
                "cases": sum(
                    r.get("condition") == condition
                    and baseline[r["case_id"]].get("factorial_cue_relation") == relation
                    for r in fixed
                ),
                "repairs": sum(
                    bool(r.get("repair"))
                    and r.get("condition") == condition
                    and baseline[r["case_id"]].get("factorial_cue_relation") == relation
                    for r in fixed
                ),
                "original_correct_harms": sum(
                    bool(r.get("harm"))
                    and r.get("condition") == condition
                    and baseline[r["case_id"]].get("factorial_cue_relation") == relation
                    for r in fixed
                ),
            }
            for condition in ("trap", "counterfactual", "ordinary")
            for relation in ("conflict", "aligned", "neutral")
        },
        "designated_lure_specific_gate": strong,
        "effect_scope": "actual_conflict_lure_repair" if true_repairs else "no_actual_lure_repair",
        "actual_nonzero_suppression_cases": sum(r.get("actual_BF16_edit_l2", 0) > 0 for r in fixed),
        "matched_control_coverage_sufficient_for_claimed_repairs": bool(matched_repairs),
    }


def select_frozen_policy(summary):
    adjusted = {**summary, "runs": []}
    for entry in summary.get("runs", []):
        gate = entry.get("policy_gate") or {}
        adjusted["runs"].append(
            {
                **entry,
                "policy_gate": {
                    **gate,
                    "eligible": gate.get("exploratory_replication_eligible", False),
                },
            }
        )
    return _original_select(adjusted)


_original_select = private.select_frozen_policy


def confirmation_gate(summary, policy):
    return any(
        e.get("verified") is True
        and e.get("phase") == "mechanism_confirmation"
        and (e.get("fixed_policy") or {}).get("policy_id") == policy.get("policy_id")
        and e.get("model_id") == policy.get("model_id")
        and (e.get("policy_gate") or {}).get("replication_candidate") is True
        for e in summary.get("runs", [])
    )


def three_lines(summary):
    entries = [e for e in summary.get("runs", []) if e.get("verified")]
    baseline, effects, fits = [], [], []
    for entry in entries:
        size = entry["model_id"].split("Qwen3.5-")[-1]
        before = entry.get("CONFIRM_trap_baseline_validity", {})
        baseline.append(f"{size} {before.get('valid_correct', '?')}/{before.get('cases', '?')}")
        support = entry.get("DISC_behavior_support", {})
        fits.append(f"{size} {support.get('lure_wrong_clean_right', 0)}쌍")
        gate = entry.get("policy_gate")
        if gate:
            effects.append(
                f"{size} 실제 함정답 교정 {gate['designated_lure_repairs']}"
                f"/기존 정답 손상 {gate['harms']}"
                f"/대조 완비 {gate['matched_control_cases']}"
                f"/일반화 기준 {'통과' if gate['eligible'] else '미충족'}"
            )
    return [
        f"FULL·native 검증 {len(entries)}/4 · 실제 충돌 함정 정답 "
        + ("; ".join(baseline) or "아직 미측정"),
        "고정 개입 " + ("; ".join(effects) or "아직 미측정; 효과 0을 뜻하지 않음"),
        "탐색 적격 쌍 "
        + ("; ".join(fits) or "아직 미측정")
        + " · 다음 "
        + summary.get("decision", "PENDING")
        + " · 새 자료 재현 후보와 일반화 성공은 별도 판정",
    ]


private.audit_run = audit_run
private.disc_behavior_support = disc_behavior_support
private.candidate_score = candidate_score
private.gate_policy = gate_policy
private.select_frozen_policy = select_frozen_policy
private.confirmation_gate = confirmation_gate
private.three_lines = three_lines
private.PROTOCOL_NOTE = (
    "factorial_v3: 명시적 풀이 없는 동일 greedy 추론. 함정·중립 쌍은 계산과 정답을 유지하고 "
    "비권위 단서만 바꿉니다. 실제 단서 충돌의 지정 함정답 교정과 "
    "기존 정답 손상을 별도로 집계합니다. "
    "작은 효과는 새 자료 재검증 후보일 뿐, 일반화 성공은 별도 엄격 기준으로 판정합니다. "
    "SAE·dense 방향을 구분하며 J-Lens 실험으로 부르지 않습니다. "
    "이번 2B는 T4에서 BF16 dtype을 유지하는 별도 하드웨어 조건입니다. "
    "BF16 하드웨어 가속 미지원과 BF16 텐서 연산 불가를 구분하며, "
    "전체 모델 검사를 통과한 결과만 인정합니다. 다른 GPU의 결과·속도와 합치지 않습니다. "
    "GPU 할당 대기와 실험 성능 실패도 별개입니다."
)

for _key, _value in vars(private).copy().items():
    if not _key.startswith("_") and _key not in {"ROOT"}:
        globals()[_key] = _value


if __name__ == "__main__":
    private.main()
