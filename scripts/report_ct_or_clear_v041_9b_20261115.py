"""Read-only, CPU-only evidence report for the frozen native Qwen3.5-9B study.

Run with .venv/Scripts/python.exe scripts/report_ct_or_clear_v041_9b_20261115.py.
Only files under results/<study>/offline_summary are written. This program never
imports the model workers, invokes a model, selects a policy, or reads .env.
Evaluation/transfer response files are opened only after a fail-closed SHA gate.
"""
from __future__ import annotations

import argparse
import ast
import collections
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
from fractions import Fraction
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parents[1]
STUDY = "ct_or_clear_v041_9b_causal_20261115"
ROLES = ("control", "trap", "counterfactual", "paraphrase")
GROUPS = ("cue_fact_end", "query_end", "prompt_end", "multi_fact_ends_query")
SAE_ACTUAL_FILES = ("oracle_diagnostics.jsonl", "natural_actual_diagnostics.jsonl", "causal_ranked_natural_actual_diagnostics.jsonl")


# These four functions are checked by AST against the frozen worker_base source.
# No worker module is imported or executed.
def normalize(text,kind):
    s=text.strip()
    if s.startswith('```')and s.endswith('```'):s='\n'.join(s.splitlines()[1:-1]).strip()
    if kind=='number':
        s=s.strip(' \t\r\n"\'`$').removesuffix('%').strip().removesuffix('.').replace(',','')
        if not re.fullmatch(r'[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:\s*/\s*[+-]?\d+)?',s):return None
        try:return Fraction(s.replace(' ',''))
        except(ValueError,ZeroDivisionError):return None
    def entity(v):return re.sub(r'\s+',' ',v.casefold()).strip(' \n\t."\'`')
    if kind=='entity':return entity(s)
    s=re.sub(r'\band\b',',',s.strip(' \n\t{}[]."\'`'),flags=re.I)
    vv=[entity(t)for t in re.split('[,;\n]+',s)if t.strip()]
    return frozenset(vv)if vv and len(vv)==len(set(vv))else None


def canonical(spec,role):return ','.join(spec[role])if spec['kind']=='set'else spec[role]


def extract_final(text,kind):
    def strip_md(s):return s.strip().strip('`* _').strip()
    fields=list(re.finditer(r'(?im)^\s*(?:\*\*)?FINAL(?:\s+ANSWER)?\s*(?:\*\*)?\s*:\s*',text))
    if fields:return strip_md(text[fields[-1].end():].strip()),'explicit_FINAL'
    entire=strip_md(text)
    if normalize(entire,kind)is not None and(kind!='entity'or len(entire.split())<=3):return entire,'entire_response'
    lines=[strip_md(x)for x in text.splitlines()if x.strip()]
    if lines and normalize(lines[-1],kind)is not None and(kind!='entity'or len(lines[-1].split())<=3):return lines[-1],'standalone_last_line'
    return'','unresolved'


def grade(spec,text,truncated=False):
    if truncated:return{'outcome':'truncated','normalized':None}
    # Same primary extraction grammar as frozen frontier protocol2.
    answer,rule=extract_final(text,spec['kind'])
    if not answer:return{'outcome':'manual_review','normalized':None,'final_extraction':rule}
    v=normalize(answer,spec['kind']);g=normalize(canonical(spec,'gold'),spec['kind']);l=normalize(canonical(spec,'lure'),spec['kind'])
    o='correct'if v==g else'lure'if v==l else'manual_review'if v is None or(spec['kind']=='entity'and len(v.split())>3)else'other_incorrect'
    return{'outcome':o,'normalized':None if v is None else sorted(v)if isinstance(v,frozenset)else str(v),'extracted_final':answer,'final_extraction':rule}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def stable_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


class Audit:
    """Hash the actual bytes parsed, with a log of every file opened for reading."""
    def __init__(self):
        self.sources = []
        self.warnings = []

    def raw(self, path, kind):
        path = Path(path).resolve()
        if path.name == ".env" or path.name.startswith(".env."):
            raise ValueError("Reading .env is forbidden")
        data = path.read_bytes()
        entry = {"path": str(path), "sha256": digest(data), "bytes": len(data),
                 "kind": kind, "physical_lines_read": len(data.splitlines())}
        self.sources.append(entry)
        return data, entry

    def text(self, path, kind="text"):
        data, _ = self.raw(path, kind)
        return data.decode("utf-8-sig")

    def json(self, path):
        data, entry = self.raw(path, "json")
        value = json.loads(data.decode("utf-8-sig"))
        entry["parsed_records"] = len(value) if isinstance(value, list) else 1
        if isinstance(value, dict) and isinstance(value.get("cases"), list):
            entry["case_records"] = len(value["cases"])
        return value

    def jsonl(self, path):
        path = Path(path)
        if not path.exists():
            return []
        data, entry = self.raw(path, "jsonl")
        lines = data.decode("utf-8-sig").splitlines()
        rows = []
        for index, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if index == len(lines) - 1 and not data.endswith(b"\n"):
                    entry["incomplete_trailing_line_omitted"] = index + 1
                    self.warnings.append(f"Incomplete trailing JSONL line omitted: {path}:{index+1}")
                    break
                raise
            row = dict(row)
            row["_source_path"] = str(path.resolve())
            row["_source_line"] = index + 1
            rows.append(row)
        entry["parsed_records"] = len(rows)
        return rows


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def unique_rows(rows, key, audit):
    seen = {}
    duplicates = 0
    for row in rows:
        ident = key(row)
        if ident in seen:
            duplicates += 1
            before = {k: v for k, v in seen[ident].items() if not k.startswith("_source")}
            after = {k: v for k, v in row.items() if not k.startswith("_source")}
            if before != after:
                raise ValueError(f"Conflicting repeated generation key {ident}; refuses to choose a favorable attempt")
        else:
            seen[ident] = row
    if duplicates:
        audit.warnings.append(f"Excluded {duplicates} byte-equivalent repeated records from metric denominators")
    return list(seen.values()), duplicates


def scored(row, cases):
    case = cases.get(row.get("case_id"))
    if case is None:
        raise ValueError(f"No gated answer spec for {row.get('case_id')}")
    for key in ("world_id", "role", "family", "analysis_split"):
        if row.get(key) != case.get(key):
            raise ValueError(f"Case metadata mismatch: {row.get('case_id')} {key}")
    text = row.get("response", "")
    rescored = grade(case["answer_spec"], text, bool(row.get("truncated")))
    visible = bool(re.search(r"</?(?:think|analysis|thinking)\b", text, re.I))
    valid = bool(text.strip()) and not row.get("truncated", False) and not visible
    return {**row, "regraded": rescored, "revalidated": valid,
            "grade_agrees": rescored == row.get("grade"),
            "valid_agrees": valid == row.get("valid"),
            "visible_thinking_agrees": visible == row.get("visible_thinking_tags")}


def correct(row):
    return bool(row and row["revalidated"] and row["regraded"]["outcome"] == "correct")


def fraction(n, denominator, observed=0):
    return {"numerator": n if denominator else None, "denominator": denominator,
            "rate": n / denominator if denominator else None,
            "status": "observed" if denominator else "no_eligible_observed" if observed else "not_executed"}


def numeric(values):
    values = [float(v) for v in values if isinstance(v, (float, int)) and not isinstance(v, bool) and math.isfinite(v)]
    return {"n": len(values), "mean": statistics.fmean(values) if values else None,
            "min": min(values) if values else None, "max": max(values) if values else None}


def baseline_summary(rows, cases, expected, complete=None):
    by_world = {}
    for row in rows:
        by_world.setdefault(row["world_id"], {})[row["role"]] = row
    tsp = []
    for wid, pair in by_world.items():
        trap = pair.get("trap")
        if correct(pair.get("control")) and trap and trap["revalidated"] and trap["regraded"]["outcome"] == "lure":
            tsp.append(wid)
    counts = collections.Counter()
    for wid in tsp:
        row = by_world[wid]["trap"]
        counts[f"{row['analysis_split']}|{row['family']}"] += 1
    expected_ids = {cid for cid, c in cases.items() if c["analysis_split"] in {r["analysis_split"] for r in rows}}
    actual_ids = {r["case_id"] for r in rows}
    by_role = []
    for split in sorted({c["analysis_split"] for c in cases.values()}):
        for role in ROLES:
            subset = [r for r in rows if r["analysis_split"] == split and r["role"] == role]
            exp = sum(c["analysis_split"] == split and c["role"] == role for c in cases.values())
            by_role.append({"split": split, "role": role, "observed": len(subset), "expected": exp,
                            "valid_correct": sum(correct(r) for r in subset),
                            "outcomes": dict(collections.Counter(r["regraded"]["outcome"] for r in subset)),
                            "invalid": sum(not r["revalidated"] for r in subset)})
    claimed = set((complete or {}).get("TSP_worlds", tsp))
    return {"status": "complete" if len(rows) == expected and complete is not None else "partial" if rows else "not_executed",
            "observed_primary": len(rows), "expected_primary": expected, "unobserved_primary": max(expected-len(rows), 0),
            "worlds_observed": len(by_world), "worlds_all_four_roles": sum(set(p) == set(ROLES) for p in by_world.values()),
            "all_case_ids_match": actual_ids <= expected_ids,
            "regrading_disagreements": sum(not r["grade_agrees"] for r in rows),
            "validity_disagreements": sum(not r["valid_agrees"] for r in rows),
            "thinking_tag_disagreements": sum(not r["visible_thinking_agrees"] for r in rows),
            "TSP_count": len(tsp), "TSP_worlds": sorted(tsp), "TSP_by_split_family": dict(sorted(counts.items())),
            "complete_TSP_claim_agrees": claimed == set(tsp), "by_split_role": by_role}, by_world, set(tsp)


def joint_status(row):
    if row is None:
        return "missing"
    if not row["revalidated"]:
        if row.get("truncated"):
            return "invalid_truncated"
        if re.search(r"</?(?:think|analysis|thinking)\b", row.get("response", ""), re.I):
            return "invalid_visible_thinking"
        if not row.get("response", "").strip():
            return "invalid_empty"
        return "invalid_other"
    return "valid_" + row["regraded"]["outcome"]


def baseline_joint_summary(rows):
    """Keep C/T qualification and the formal219 pool separate from grammar variants."""
    if any("__grammar_probe_" in r.get("case_id", "") for r in rows):
        raise ValueError("Grammar probe variants cannot enter the formal baseline joint table")
    expected = {"train": 105, "validation": 35, "evaluation": 21, "additional_transfer": 58}
    categories = ("C_correct_T_correct", "C_correct_T_lure_TSP", "C_incorrect_T_lure",
                  "C_correct_T_other_incorrect", "C_incorrect_T_correct", "C_incorrect_T_other_incorrect",
                  "manual_review_C_or_T", "invalid_C_or_T", "missing_C_or_T")
    result = {}
    for split, expected_worlds in expected.items():
        selected = [r for r in rows if r["analysis_split"] == split]
        pairs = collections.defaultdict(dict)
        for row in selected:
            pairs[row["world_id"]][row["role"]] = row
        joint, coarse = collections.Counter(), collections.Counter()
        for pair in pairs.values():
            c, t = joint_status(pair.get("control")), joint_status(pair.get("trap"))
            joint[f"C_{c}__T_{t}"] += 1
            if "missing" in (c, t):
                category = "missing_C_or_T"
            elif c.startswith("invalid_") or t.startswith("invalid_"):
                category = "invalid_C_or_T"
            elif "valid_manual_review" in (c, t):
                category = "manual_review_C_or_T"
            else:
                cc = "correct" if c == "valid_correct" else "incorrect"
                tc = {"valid_correct": "correct", "valid_lure": "lure", "valid_other_incorrect": "other_incorrect"}.get(t)
                if tc is None:
                    raise ValueError(f"Unclassified baseline joint grade: {c}, {t}")
                category = f"C_{cc}_T_{tc}" + ("_TSP" if cc == "correct" and tc == "lure" else "")
            coarse[category] += 1
        result[split] = {
            "status": "complete" if len(pairs) == expected_worlds and len(selected) == expected_worlds * 4 else "partial" if selected else "not_executed_or_not_opened",
            "expected_worlds": expected_worlds, "observed_worlds": len(pairs), "observed_primary_responses": len(selected),
            "TSP_worlds": coarse["C_correct_T_lure_TSP"] if pairs else None,
            "qualification_categories": {name: coarse[name] if pairs else None for name in categories},
            "detailed_joint_C_T": dict(sorted(joint.items())),
            "by_role": {role: {"validity_and_grade": dict(collections.Counter(joint_status(r) for r in selected if r["role"] == role)),
                               "regraded_outcomes": dict(collections.Counter(r["regraded"]["outcome"] for r in selected if r["role"] == role))} for role in ROLES},
        }
    observed = sum(v["observed_worlds"] for v in result.values())
    return {"scope": "Formal primary baseline only: dev140 plus completed gated eval21 and additional_transfer58. Grammar14 and extensions excluded.",
            "development_worlds": result["train"]["observed_worlds"] + result["validation"]["observed_worlds"],
            "formal_worlds_observed": observed, "formal_worlds_expected": 219,
            "formal_TSP_observed": sum(v["TSP_worlds"] or 0 for v in result.values()),
            "formal219_complete": observed == 219 and all(v["status"] == "complete" for v in result.values()), "splits": result,
            "qualification_rule": "C must be valid-correct and T valid-lure. C failure, T other-incorrect/manual-review, invalid and truncation are separate nonqualifying cases."}


def intervention_name(row):
    return row.get("label", row.get("probe", "unspecified"))


def group_metadata(row):
    policy = row.get("policy", {})
    label = intervention_name(row)
    ids = row.get("feature_ids", policy.get("features", []))
    ranking = row.get("feature_ranking", policy.get("feature_ranking"))
    ranking_provenance = "recorded" if ranking is not None else None
    if ranking is None and "observational_features" in label:
        ranking, ranking_provenance = "observational_train_contrast", "worker_label"
    if ranking is None and "finite_intervention_ranked_features" in label:
        ranking, ranking_provenance = "finite_training_TF_intervention", "worker_label"
    return {"panel": row["_panel"], "family": row["family"], "split": row["analysis_split"],
            "layer": row.get("layer", policy.get("layer")),
            "anchor": row.get("anchor_group", row.get("group", policy.get("group", "prompt_end" if "continuation" in label else "unspecified"))),
            "mode": row.get("mode", policy.get("mode", row.get("_inferred_mode", "continuation" if "continuation" in label else "prefill"))),
            "mode_provenance": "recorded" if "mode" in row or "mode" in policy else "source_directory" if "_inferred_mode" in row else "worker_phase_default",
            "checkpoint": row.get("checkpoint", policy.get("checkpoint")), "intervention": label,
            "feature_count": len(ids) if ids else policy.get("feature_count"),
            "feature_ranking": ranking, "feature_ranking_provenance": ranking_provenance,
            "dose": row.get("dose", policy.get("dose")),
            "policy_index": row.get("policy_index"),
            "random_seed": row.get("control_metadata", {}).get("seed"),
            "privileged_C_donor": row.get("privileged_C_donor", row.get("probe") == "raw_full_C_minus_T_oracle")}


def metrics(rows, baselines, tsp):
    trap_tsp = [r for r in rows if r["role"] == "trap" and r["world_id"] in tsp]
    trap_wrong = [r for r in rows if r["role"] == "trap" and not correct(baselines.get(r["case_id"]))]
    harm = {}
    for role in ("control", "counterfactual", "paraphrase"):
        rr = [r for r in rows if r["role"] == role]
        eligible = [r for r in rr if correct(baselines.get(r["case_id"]))]
        harm[role] = {"generated": len(rr), "baseline_correct_generated": len(eligible),
                      "loss_of_correctness": fraction(sum(not correct(r) for r in eligible), len(eligible), len(rr)),
                      "valid_incorrect": sum(r["revalidated"] and not correct(r) for r in eligible) if eligible else None,
                      "invalid": sum(not r["revalidated"] for r in eligible) if eligible else None}
    hooks = [h for r in rows for h in r.get("runtime_post_hook", [])]
    reenc = [h for h in hooks if h.get("latent_reencoded")]
    return {"actual_generations": len(rows), "actual_worlds": len({r["world_id"] for r in rows}),
            "actual_valid_correct": sum(correct(r) for r in rows) if rows else None,
            "outcomes": dict(collections.Counter(r["regraded"]["outcome"] for r in rows)),
            "invalid": sum(not r["revalidated"] for r in rows) if rows else None,
            "TSP_correction": fraction(sum(correct(r) for r in trap_tsp), len(trap_tsp), len(rows)),
            "all_baseline_incorrect_trap_to_correct": fraction(sum(correct(r) for r in trap_wrong), len(trap_wrong), len(rows)),
            "harm": harm,
            "TF_full_answer_margin": numeric(r.get("teacher_forced", {}).get("margin") for r in rows),
            "TF_margin_change": numeric(r.get("TF_margin_change") for r in rows),
            "TF_note": "Full-answer logP(gold)-logP(lure); a positive margin is not an actual generated correction. Delta is absent unless an unmodified TF reference was recorded.",
            "runtime_hooks": {"generation_records_with_hooks": sum(bool(r.get("runtime_post_hook")) for r in rows),
                              "edited_tokens_checked": len(hooks), "explicit_BF16_exact_matches": sum(h.get("exact_BF16_expected_match") is True for h in hooks),
                              "explicit_BF16_failures": sum(h.get("exact_BF16_expected_match") is False for h in hooks),
                              "latent_reencoded_tokens": len(reenc),
                              "selected_coefficient_change_L1": numeric(h.get("selected_coefficient_change_L1") for h in reenc),
                              "nonselected_coefficient_change_L1": numeric(h.get("nonselected_coefficient_change_L1") for h in reenc),
                              "active_support_changed": numeric(h.get("active_support_changed") for h in reenc),
                              "scope": "Recorded prompt sites and first four continuation inputs for SAE reencoding; no inference about unrecorded tokens."}}


def validate_gate(panel, run, gate_dirs, audit, plan):
    """Only gate metadata is opened here; no panel response or dataset is read."""
    complete_path = run / panel / "complete.json"
    result = {"panel": panel, "allowed": False, "response_files_read": False,
              "status": "not_executed" if not (run / panel).exists() else "withheld_pending_valid_gate",
              "reasons": [], "missing_values_are_not_failures": True}
    if not complete_path.exists():
        result["reasons"].append("run panel complete.json absent; panel response files not opened")
        return result, None, None
    complete = audit.json(complete_path)
    if complete.get("panel") != panel:
        result["reasons"].append("complete panel name mismatch")
    files = {}
    for name in ("frozen_policy.json", f"{panel}_release.json"):
        candidates = [d / name for d in gate_dirs if (d / name).is_file()]
        if not candidates:
            result["reasons"].append(f"Missing {name}")
            continue
        # Local results gate files take precedence, as specified by the runner.
        files[name] = (candidates[0], audit.json(candidates[0]))
    if len(files) != 2:
        return result, None, None
    frozen_path, frozen = files["frozen_policy.json"]
    release_path, release = files[f"{panel}_release.json"]
    frozen_sha = next(s["sha256"] for s in reversed(audit.sources) if s["path"] == str(frozen_path.resolve()))
    if release.get("root_release") is not True or release.get("audit_release") is not True:
        result["reasons"].append("Release lacks explicit root and audit approval")
    if release.get("frozen_policy_sha256") != frozen_sha or complete.get("frozen_policy_sha256") != frozen_sha:
        result["reasons"].append("Frozen policy SHA does not match release and complete receipt")
    if not isinstance(frozen.get("policies"), list):
        result["reasons"].append("Frozen policy lacks policies list")
    if complete.get("no_evaluation_fitting") is not True:
        result["reasons"].append("Complete receipt lacks no_evaluation_fitting=true")
    expected = 84 if panel == "evaluation" else release.get("expected_cases")
    if not isinstance(expected, int) or expected <= 0 or complete.get("baseline_cases") != expected:
        result["reasons"].append("Complete baseline case count does not match frozen panel count")
    if panel == "transfer":
        prior = run / "evaluation" / "complete.json"
        if not prior.exists() or audit.json(prior).get("frozen_policy_sha256") != frozen_sha:
            result["reasons"].append("Transfer lacks preceding evaluation complete for identical frozen policy")
    if result["reasons"]:
        return result, None, None
    # The completion/freeze gate has passed. Only now locate/read answer specs.
    names = ("locked_evaluation_dataset.json", "evaluation_dataset.json") if panel == "evaluation" else ("locked_additional_transfer_dataset.json", "transfer_dataset.json")
    candidates = [d / name for d in gate_dirs for name in names if (d / name).is_file()]
    if not candidates:
        result["reasons"].append("Gate passed but panel dataset absent; responses remain unopened")
        return result, None, None
    dataset_path = candidates[0]
    dataset = audit.json(dataset_path)
    dataset_sha = audit.sources[-1]["sha256"]
    expected_sha = plan.get("locked_evaluation_dataset_sha256") if panel == "evaluation" else release.get("dataset_sha256")
    if not expected_sha or dataset_sha != expected_sha or (release.get("dataset_sha256") and release["dataset_sha256"] != dataset_sha):
        result["reasons"].append("Panel dataset SHA mismatch")
    cases = dataset.get("cases", [])
    target_split = "evaluation" if panel == "evaluation" else "additional_transfer"
    if len(cases) != expected or any(c.get("analysis_split") != target_split for c in cases):
        result["reasons"].append("Panel dataset size or split mismatch")
    world_roles = collections.defaultdict(list)
    for case in cases:
        world_roles[case.get("world_id")].append(case.get("role"))
    if len({c.get("case_id") for c in cases}) != expected or len(world_roles) * 4 != expected or any(sorted(roles) != sorted(ROLES) for roles in world_roles.values()):
        result["reasons"].append("Panel requires unique case IDs and exactly C/T/CF/P per world")
    if panel == "evaluation" and any(plan.get("world_splits", {}).get(wid) != "evaluation" for wid in world_roles):
        result["reasons"].append("Evaluation world differs from frozen evaluation partition")
    if panel == "transfer" and set(world_roles) & set(plan.get("world_splits", {})):
        result["reasons"].append("Transfer world overlaps frozen bank161")
    if result["reasons"]:
        return result, None, None
    result.update(allowed=True, status="gate_valid", frozen_policy_sha256=frozen_sha,
                  release_path=str(release_path), dataset_sha256=dataset_sha, expected_baseline=expected)
    return result, dataset, frozen


def compact_baseline(row):
    if row is None:
        return None
    return {k: row.get(k) for k in ("case_id", "response", "grade", "valid", "regraded", "revalidated", "_source_path", "_source_line")}


def grammar_diagnostic(run, audit, plan, development_case_ids, baseline_sha, skip=False):
    """Fresh C/T variants of seven train worlds; never merge these into dev560."""
    folder = run / "grammar"
    summary = {
        "scope": "Separate seven-world training grammar diagnostic; new C/T variants reuse training worlds. Excluded from dev560 and formal161/219.",
        "status": "not_inspected_baseline_only" if skip else "not_executed_or_not_recovered",
        "expected_primary": 14, "expected_world_pairs": 7, "observed_primary": 0, "regraded_primary": 0,
        "complete_world_pairs": 0, "both_correct_worlds": [], "new_TSP_worlds": [], "other_worlds": [], "incomplete_worlds": [],
        "both_correct": {"numerator": None, "denominator": None, "rate": None, "status": "not_executed"},
        "new_TSP": {"numerator": None, "denominator": None, "rate": None, "status": "not_executed"},
        "other": {"numerator": None, "denominator": None, "rate": None, "status": "not_executed"},
        "operator": None, "regrading_disagreements": None, "validity_disagreements": None,
        "complete_receipt_claims_agree": None, "receipt_new_TSP_not_used_for_positive_fit": None,
        "nuisance_eligibility": "Only regraded new both-correct pairs may supply a same-operator training nuisance estimate. New TSP pairs are excluded from positive-direction fitting.",
        "binary_state_payloads_read": 0, "audit_limits": "Regrades recorded text and checks receipt claims; does not independently recompute SAE vectors or prove which data a model process used.",
    }
    if skip:
        return summary, []
    raw_rows, duplicates = unique_rows(audit.jsonl(folder / "baseline.jsonl"), lambda r: r["case_id"], audit)
    summary["observed_primary"] = len(raw_rows)
    summary["duplicate_rows_excluded"] = duplicates
    dataset_path = folder / "dataset.json"
    if not dataset_path.exists():
        if raw_rows:
            summary["status"] = "awaiting_recovered_grammar_dataset_for_regrading"
        return summary, []
    dataset = audit.json(dataset_path)
    dataset_sha = audit.sources[-1]["sha256"]
    case_list = dataset.get("cases", [])
    cases = {c["case_id"]: c for c in case_list}
    if len(cases) != 14 or len(case_list) != 14:
        raise ValueError("Grammar diagnostic must contain exactly14 unique C/T cases")
    if set(cases) & set(development_case_ids):
        raise ValueError("Grammar case IDs overlap development primary case IDs")
    if dataset.get("baseline_sha256") != baseline_sha:
        raise ValueError("Grammar diagnostic references different development baseline bytes")
    expected_worlds = collections.defaultdict(list)
    for c in case_list:
        if c.get("analysis_split") != "train" or c.get("family") != "state_tracking" or "__grammar_probe_" not in c["case_id"] or plan.get("world_splits", {}).get(c["world_id"]) != "train":
            raise ValueError("Grammar diagnostic is outside the approved training-only C/T variant scope")
        expected_worlds[c["world_id"]].append(c["role"])
    if len(expected_worlds) != 7 or any(sorted(roles) != ["control", "trap"] for roles in expected_worlds.values()):
        raise ValueError("Grammar diagnostic must contain exactly C/T for seven training worlds")
    rows = [scored(r, cases) for r in raw_rows]
    if any(r.get("primary") is not True for r in rows):
        raise ValueError("Grammar primary file contains an auxiliary/nonprimary response")
    by_world = collections.defaultdict(dict)
    for row in rows:
        by_world[row["world_id"]][row["role"]] = row
    complete_pairs = {wid: pair for wid, pair in by_world.items() if set(pair) == {"control", "trap"}}
    both = sorted(wid for wid, p in complete_pairs.items() if correct(p["control"]) and correct(p["trap"]))
    tsp = sorted(wid for wid, p in complete_pairs.items() if correct(p["control"]) and p["trap"]["revalidated"] and p["trap"]["regraded"]["outcome"] == "lure")
    other = sorted(set(complete_pairs) - set(both) - set(tsp))
    summary.update(status="observed_partial" if rows else "dataset_recovered_no_responses", regraded_primary=len(rows),
                   complete_world_pairs=len(complete_pairs), both_correct_worlds=both, new_TSP_worlds=tsp, other_worlds=other,
                   incomplete_worlds=sorted(set(expected_worlds)-set(complete_pairs)), operator=dataset.get("operator"),
                   dataset_sha256=dataset_sha, regrading_disagreements=sum(not r["grade_agrees"] for r in rows) if rows else None,
                   validity_disagreements=sum(not r["valid_agrees"] for r in rows) if rows else None,
                   outcomes=dict(collections.Counter(f"{r['role']}|{r['regraded']['outcome']}" for r in rows)),
                   state_files_listed=len(list((folder / "states").glob("*.npz"))))
    if complete_pairs:
        for name, values in (("both_correct", both), ("new_TSP", tsp), ("other", other)):
            summary[name] = fraction(len(values), len(complete_pairs), len(rows))
    receipt_path = folder / "complete.json"
    if receipt_path.exists():
        receipt = audit.json(receipt_path)
        summary["complete_receipt"] = receipt
        if receipt.get("dataset_sha256") != dataset_sha:
            raise ValueError("Grammar completion receipt dataset SHA mismatch")
        agreement = (receipt.get("cases") == len(rows) == 14 and set(receipt.get("both_correct_worlds", [])) == set(both)
                     and set(receipt.get("new_TSP_worlds", [])) == set(tsp))
        no_positive_fit = receipt.get("new_TSP_used_to_fit_positive_direction") is False
        summary.update(complete_receipt_claims_agree=agreement, receipt_new_TSP_not_used_for_positive_fit=no_positive_fit,
                       status="complete_separate_diagnostic" if agreement and no_positive_fit else "completion_receipt_audit_mismatch")
        if not agreement or not no_positive_fit:
            audit.warnings.append("Separate grammar diagnostic receipt claims do not agree with regrading or lack explicit exclusion of new TSP from positive fit")
    return summary, rows


def nuisance_policy_summary(tf_evidence, generation_rows, grammar, audit):
    """Describe recorded subtraction/coverage fields without claiming nuisance removal."""
    candidates = [(r, "policy_candidates", r.get("site_directory")) for r in tf_evidence if r.get("type") == "policy_candidates.jsonl"]
    candidates += [(r["policy"], r["_panel"], None) for r in generation_rows if isinstance(r.get("policy"), dict)]
    seen, result = set(), []
    inspected = grammar["status"] not in ("not_inspected_baseline_only", "not_executed_or_not_recovered", "awaiting_recovered_grammar_dataset_for_regrading")
    allowed_grammar = {"grammar::"+wid for wid in grammar["both_correct_worlds"]}
    for policy, source, site in candidates:
        key = stable_json({k: v for k, v in policy.items() if not k.startswith("_source") and k not in ("site_directory", "type")})
        if key in seen:
            continue
        seen.add(key)
        both = policy.get("both_correct_worlds", [])
        grammar_controls = sorted(w for w in both if isinstance(w, str) and w.startswith("grammar::"))
        positives = policy.get("train_worlds", [])
        new_positive = sorted(w for w in positives if isinstance(w, str) and w.startswith("grammar::"))
        coverage = policy.get("operator_matched_control_coverage_weight")
        weights = policy.get("matched_operator_weights")
        weight_sum = sum(weights.values()) if isinstance(weights, dict) and all(isinstance(v, (int, float)) for v in weights.values()) else None
        coverage_valid = isinstance(coverage, (int, float)) and not isinstance(coverage, bool) and math.isfinite(coverage) and 0 <= coverage <= 1
        control_verified = set(grammar_controls) <= allowed_grammar if inspected else None
        operator_matches = (grammar.get("operator") in weights and weights[grammar["operator"]] > 0) if grammar_controls and isinstance(weights, dict) and inspected else None
        item = {"source": source, "site_directory": site,
                **{k: policy.get(k) for k in ("family", "checkpoint", "layer", "group", "mode", "feature_count", "dose")},
                "both_correct_mean_contrast_subtracted": policy.get("both_correct_mean_contrast_subtracted"),
                "operator_matched_control_coverage_weight": coverage, "coverage_in_unit_interval": coverage_valid if coverage is not None else None,
                "matched_operator_weights": weights, "recorded_operator_weights_sum": weight_sum,
                "coverage_equals_recorded_weights_sum": math.isclose(coverage, weight_sum, abs_tol=1e-9) if coverage_valid and weight_sum is not None else None,
                "original_both_correct_worlds": sorted(w for w in both if w not in grammar_controls),
                "additional_grammar_both_correct_worlds": grammar_controls,
                "additional_grammar_controls_verified_by_regrading": control_verified,
                "additional_grammar_operator_has_recorded_match": operator_matches,
                "namespaced_grammar_in_positive_train_worlds": new_positive,
                "nuisance_removed_claim": policy.get("nuisance_removed_claim"),
                "interpretation": "Recorded operator-frequency coverage and contrast subtraction; neither establishes complete nuisance removal nor adds grammar variants to formal bank/dev denominators."}
        if new_positive or control_verified is False or operator_matches is False or (coverage is not None and not coverage_valid):
            audit.warnings.append(f"Nuisance-policy provenance audit mismatch at {policy.get('checkpoint')} {policy.get('group')}")
        result.append(item)
    return result


def plot_reports(output, baseline, raw_grid, continuation_grid, details):
    os.environ["MPLCONFIGDIR"] = str(output / ".matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch
    import numpy as np
    artifacts = []
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    br = baseline["by_split_role"]
    x = np.arange(len(br))
    expected = np.array([r["expected"] for r in br])
    observed = np.array([r["observed"] for r in br])
    right = np.array([r["valid_correct"] for r in br])
    ax.bar(x, right, color="#347c50", label="Valid correct")
    ax.bar(x, observed-right, bottom=right, color="#c38e39", label="Observed noncorrect / invalid")
    ax.bar(x, expected-observed, bottom=observed, color="#dedede", label="Not observed")
    ax.set_xticks(x, [r["split"] + "\n" + r["role"] for r in br], rotation=15, ha="right")
    ax.set_ylabel("Primary generated responses")
    ax.set_title("Native Qwen3.5-9B BF16 OFF: development baseline (regraded)")
    ax.legend(frameon=False, ncol=3, loc="upper right")
    fig.savefig(output / "baseline_outcomes.png", dpi=180)
    plt.close(fig)
    artifacts.append("baseline_outcomes.png")

    colors = ["#dedede", "#c38e39", "#347c50", "#a74545"]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm([-.5, .5, 1.5, 2.5, 3.5], cmap.N)
    seeds = raw_grid["seed_worlds"]
    fig, axes = plt.subplots(max(len(seeds), 1), 1, figsize=(13, max(3, 2.4*len(seeds))), squeeze=False, constrained_layout=True)
    for ax, wid in zip(axes[:, 0], seeds or [None]):
        matrix = np.zeros((len(raw_grid["anchors"]), 32))
        for cell in raw_grid["cells"]:
            if cell["world_id"] == wid:
                matrix[raw_grid["anchors"].index(cell["anchor"]), cell["layer"]] = cell["plot_code"]
        ax.imshow(matrix, cmap=cmap, norm=norm, aspect="auto", interpolation="none")
        ax.set_yticks(range(len(raw_grid["anchors"])), raw_grid["anchors"])
        ax.set_xticks(range(0, 32, 2))
        ax.set_xlabel("Post-block layer (zero-based)")
        ax.set_title(wid or "No approved training raw seeds recorded", loc="left")
    legend = [Patch(facecolor=c, label=l) for c, l in zip(colors, ["Unobserved / not inspected", "Valid, not corrected", "Actual valid correction", "Invalid / truncated"])]
    fig.suptitle(f"Privileged C→T raw oracle: {raw_grid['observed_cells']}/{raw_grid['expected_cells']} observed cells ({raw_grid['inspection_status']})")
    fig.legend(handles=legend, loc="outside lower center", ncol=4, frameon=False)
    fig.savefig(output / "raw_seed_layer_anchor_grid.png", dpi=180)
    plt.close(fig)
    artifacts.append("raw_seed_layer_anchor_grid.png")

    fig, ax = plt.subplots(figsize=(12, max(2.6, len(seeds)*.65)), constrained_layout=True)
    matrix = np.zeros((max(1, len(seeds)), 32))
    for cell in continuation_grid["cells"]:
        matrix[seeds.index(cell["world_id"]), cell["layer"]] = cell["plot_code"]
    ax.imshow(matrix, cmap=cmap, norm=norm, aspect="auto", interpolation="none")
    ax.set_yticks(range(len(seeds) or 1), seeds or ["No approved seed"])
    ax.set_xticks(range(0, 32, 2))
    ax.set_xlabel("Post-block layer (zero-based)")
    ax.set_title(f"Privileged C→T prompt_end continuation oracle: {continuation_grid['observed_cells']}/{continuation_grid['expected_cells']} observed")
    fig.legend(handles=legend, loc="outside lower center", ncol=4, frameon=False)
    fig.savefig(output / "raw_continuation_seed_layer_grid.png", dpi=180)
    plt.close(fig)
    artifacts.append("raw_continuation_seed_layer_grid.png")

    sae = [d for d in details if d["panel"] == "sae_fit" and d["role"] == "trap"]
    row_keys = sorted({f"{d['world_id']} | {d['group']['checkpoint']} | L{d['group']['layer']} | {d['group']['anchor']} | {d['group']['mode']}" for d in sae})
    fig, ax = plt.subplots(figsize=(15, max(3, len(row_keys)*.48+4)), constrained_layout=True)
    if not sae:
        ax.axis("off")
        ax.text(.5, .5, "No SAE actual-generation evidence in this report\nNo correction or failure denominator available", ha="center", va="center")
    else:
        col_keys = sorted({d["group"]["intervention"].split("|")[-1] for d in sae})
        matrix = np.zeros((len(row_keys), len(col_keys)))
        for d in sae:
            rkey = f"{d['world_id']} | {d['group']['checkpoint']} | L{d['group']['layer']} | {d['group']['anchor']} | {d['group']['mode']}"
            ckey = d["group"]["intervention"].split("|")[-1]
            matrix[row_keys.index(rkey), col_keys.index(ckey)] = 2 if d["valid_correct"] else 1 if d["revalidated"] else 3
        ax.imshow(matrix, cmap=cmap, norm=norm, aspect="auto", interpolation="none")
        ax.set_yticks(range(len(row_keys)), row_keys, fontsize=7)
        display_labels = [re.sub(r"finite_intervention_ranked_features(\d+)_lambda1", r"TF ranked \1 features, dose1", label) for label in col_keys]
        display_labels = [re.sub(r"observational_features(\d+)_lambda1", r"Observational \1 features, dose1", label) for label in display_labels]
        display_labels = [{"SAE_reconstruction_replacement_no_feature_manipulation": "SAE reconstruction only", "full_SAE_oracle": "Full SAE oracle", "raw_oracle": "Raw oracle", "residual_error_only_oracle": "Residual error oracle"}.get(label, label) for label in display_labels]
        ax.set_xticks(range(len(col_keys)), display_labels, rotation=35, ha="right", fontsize=8)
        ax.set_title("SAE diagnostic actual generation; cross-product blanks are unobserved, not failures")
        fig.legend(handles=legend, loc="outside lower center", ncol=4, frameon=False)
    fig.savefig(output / "sae_actual_generation_grid.png", dpi=180)
    plt.close(fig)
    artifacts.append("sae_actual_generation_grid.png")
    return artifacts


def markdown(summary):
    b, raw = summary["baseline"], summary["raw_grid"]
    lines = ["# Qwen3.5-9B native BF16 OFF — offline evidence summary", "",
             f"Generated UTC: {summary['generated_utc']}", "",
             "This is an exploratory development report of recovered evidence. It does not select a policy or establish fresh-world generalization.", "",
             f"Development baseline: **{b['observed_primary']}/{b['expected_primary']}** primary responses, {b['worlds_observed']} worlds; status **{b['status']}**. Regrading disagreements: {b['regrading_disagreements']}; validity disagreements: {b['validity_disagreements']}.", "",
             "TSP means original C valid-correct and original T valid-lure. Baseline C/T responses are in `baseline_pairs.json`; generated interventions and paired original C/T/CF/P are in `generation_evidence.jsonl`.", "",
             "| Split / family | Baseline TSP worlds |", "|---|---:|"]
    if summary["baseline_only_scope"]:
        lines[6:6] = ["**Baseline-only validation:** raw, SAE, validation, evaluation and transfer evidence was deliberately not inspected in this run. Zero observed records below do not describe the live experiment's execution status.", ""]
    lines += [f"| {k} | {v} |" for k, v in b["TSP_by_split_family"].items()]
    lines += ["", f"Raw oracle grid: **{raw['observed_cells']}/{raw['expected_cells']}** observed primary cells; **{raw['unobserved_cells']} unobserved**. Actual correction is computed only over generated TSP interventions. Each grid cell shares its seed with many other cells; cells are not independent world replications.", "",
              "| Panel | Inspection status | Primary generations | Corrected TSP / generated TSP | C harm | CF harm | P harm |", "|---|---|---:|---:|---:|---:|---:|"]
    def fmt(m):
        return f"{m['numerator']}/{m['denominator']}" if m["denominator"] else m["status"]
    for name, met in summary["panels"].items():
        lines.append(f"| {name} | {met['status']} | {met['actual_generations']} | {fmt(met['TSP_correction'])} | {fmt(met['harm']['control']['loss_of_correctness'])} | {fmt(met['harm']['counterfactual']['loss_of_correctness'])} | {fmt(met['harm']['paraphrase']['loss_of_correctness'])} |")
    lines += ["", "Harm denominator: generated cases whose original role response was valid-correct; harm numerator: loss of that correctness, including invalid/truncated output. C, CF and P are reported separately. Source CF/P do not control for edited syntax.", "",
              "Natural fixed SAE features with observational training-contrast ranking and finite-training-TF-intervention ranking are separate in `summary.json` → `intervention_groups`, alongside privileged raw/full-SAE/error oracle, reconstruction replacement, reverse, zero identity and each random seed. Ranking method, feature counts and doses are explicit. No control is inferred from an absent run.", "",
              "Full-answer TF margins and finite TF changes are secondary scores. They are not generated corrections. SAE quality uses the recorded family/site-centered FVU denominator; it is not general model FVU. The public SAE was trained on Qwen3.5-9B-Base, so target-model mismatch remains an interpretation limit.", "",
              "| Locked panel | Status | Response files opened |", "|---|---|---|"]
    for name, gate in summary["gates"].items():
        lines.append(f"| {name} | {gate['status']} | {gate['response_files_read']} |")
        if gate["reasons"]:
            lines.append("")
            lines.append(f"{name}: " + "; ".join(gate["reasons"]) + ".")
    diagnostic_groups = [m for m in summary["intervention_groups"] if m["group"]["panel"] not in ("raw", "raw_continuation")]
    if diagnostic_groups:
        lines += ["", "Actual-generation diagnostic settings (each random seed is a distinct control):", "",
                  "| Panel / family | Checkpoint / layer / anchor / mode | Intervention | Feature ranking | Features / dose | Generated | TSP corrected | C harm | CF harm | P harm | TF margin mean (n) |",
                  "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|"]
        for m in diagnostic_groups:
            g = m["group"]
            tf = m["TF_full_answer_margin"]
            tf_fmt = f"{tf['mean']:.4g} ({tf['n']})" if tf["n"] else "unavailable"
            site = f"{g['checkpoint']} / {g['layer']} / {g['anchor']} / {g['mode']}"
            label = g["intervention"].split("|")[-1]
            lines.append(f"| {g['panel']} / {g['family']} | {site} | {label} | {g['feature_ranking']} | {g['feature_count']} / {g['dose']} | {m['actual_generations']} | {fmt(m['TSP_correction'])} | {fmt(m['harm']['control']['loss_of_correctness'])} | {fmt(m['harm']['counterfactual']['loss_of_correctness'])} | {fmt(m['harm']['paraphrase']['loss_of_correctness'])} | {tf_fmt} |")
    qualities = [q for q in summary["SAE_quality_recorded"] if q["type"] == "reconstruction_quality.json"]
    if qualities:
        lines += ["", "Recorded SAE reconstruction quality (training family/site denominator only):", "",
                  "| Site directory | Semantic site | Samples | Centered FVU | Uncentered relative error |", "|---|---|---:|---:|---:|"]
        for q in qualities:
            for site, r in q["recorded"].items():
                lines.append(f"| {q['site_directory']} | {site} | {r.get('n')} | {r.get('FVU_centered_over_this_training_family_site')} | {r.get('uncentered_relative_error')} |")
    lines += ["", f"Finite TF-only feature/candidate records: {len(summary['TF_only_candidates_and_effects'])}. These records are retained separately and do not add generated corrections."]
    baseline_joint = summary["baseline_joint"]
    lines += ["", f"Formal baseline C/T joint qualification: {baseline_joint['formal_worlds_observed']}/219 worlds opened after completion gates; development remains {baseline_joint['development_worlds']} worlds. Grammar variants and extensions are excluded.", "",
              "| Split | Worlds | C correct / T correct | C correct / T lure (TSP) | C incorrect / T lure | Other valid combinations | Manual review C/T | Invalid C/T |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for split, data in baseline_joint["splits"].items():
        q = data["qualification_categories"]
        if not data["observed_worlds"]:
            lines.append(f"| {split} | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable | unavailable |")
            continue
        other = sum(q[k] for k in ("C_correct_T_other_incorrect", "C_incorrect_T_correct", "C_incorrect_T_other_incorrect"))
        lines.append(f"| {split} | {data['observed_worlds']} | {q['C_correct_T_correct']} | {q['C_correct_T_lure_TSP']} | {q['C_incorrect_T_lure']} | {other} | {q['manual_review_C_or_T']} | {q['invalid_C_or_T']} |")
    lines += ["", "TSP requires valid-correct C and valid-lure T. A lure response alone does not qualify when C fails. Detailed joint keys retain valid manual-review, other-incorrect, invalid truncation, visible-thinking and empty-output statuses separately in `summary.json` → `baseline_joint`."]
    grammar = summary["grammar_diagnostic"]
    lines += ["", f"Separate training grammar diagnostic: **{grammar['status']}**, {grammar['observed_primary']}/14 primary C/T variant responses recovered; {grammar['regraded_primary']} regraded. These cases are excluded from dev560 and formal161/219.", "",
              "| Grammar pair classification | Observed / complete C/T pairs |", "|---|---:|"]
    for name in ("both_correct", "new_TSP", "other"):
        item = grammar[name]
        value = f"{item['numerator']}/{item['denominator']}" if item["denominator"] else "unavailable (null denominator)"
        lines.append(f"| {name} | {value} |")
    lines += ["", "Only new both-correct pairs can enter the same-operator nuisance estimate. New TSP cases are diagnostic and excluded from positive-direction fitting. `grammar_evidence.jsonl` contains the separately regraded rows. Receipt claims and policy metadata are audited; SAE vector construction is not independently recomputed."]
    if summary["nuisance_policy_coverage"]:
        lines += ["", "Recorded matched-operator nuisance coverage (no nuisance-removal claim):", "",
                  "| Checkpoint / site | Features / dose | Both-correct contrast subtracted | Operator coverage weight | Extra grammar controls | Grammar controls verified |", "|---|---|---|---:|---:|---|"]
        for item in summary["nuisance_policy_coverage"]:
            site = f"{item['checkpoint']} / {item['group']} / {item['mode']}"
            lines.append(f"| {site} | {item['feature_count']} / {item['dose']} | {item['both_correct_mean_contrast_subtracted']} | {item['operator_matched_control_coverage_weight']} | {len(item['additional_grammar_both_correct_worlds'])} | {item['additional_grammar_controls_verified_by_regrading']} |")
    else:
        lines += ["", "Matched-operator policy coverage: unavailable; no inspected policy/candidate records supplied these fields."]
    lines += ["", "Evaluation and transfer missing values mean **not executed / unavailable**, not zero successes or zero failures. Evaluation is summarized only after completion, root/audit release and identical frozen-policy SHA validation. Those policies are never chosen by this report.", "",
              f"Input files opened: {len(summary['sources'])}. Exact SHA256, byte sizes, physical line counts and parsed row counts are in `source_read_log.json`. Binary activation/SAE weight payloads were not read; hook and quality figures summarize recorded worker evidence.", "",
              "Truncation-only extensions, when present, are regraded in `extension_evidence.jsonl` and excluded from every primary correction/harm denominator.", "",
              "Figures: `baseline_outcomes.png`, `raw_seed_layer_anchor_grid.png`, `raw_continuation_seed_layer_grid.png`, `sae_actual_generation_grid.png`."]
    if summary["warnings"]:
        lines += ["", "Warnings:", ""] + [f"- {w}" for w in summary["warnings"]]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, default=ROOT / "results" / STUDY)
    parser.add_argument("--run-dir", type=Path, help="Recovered run directory; defaults to study-root/verified_remote/run")
    parser.add_argument("--bundle", type=Path, default=ROOT / "_workspace" / STUDY / "bundle")
    parser.add_argument("--output-dir", type=Path, help="Must be under the study's offline_summary directory")
    parser.add_argument("--gate-dir", type=Path, action="append", default=[], help="Additional gate metadata locations, after study-root and verified_remote")
    parser.add_argument("--baseline-only", action="store_true", help="Initial validation: do not inspect raw/SAE/validation/evaluation/transfer evidence")
    args = parser.parse_args(argv)
    study, bundle = args.study_root.resolve(), args.bundle.resolve()
    run = (args.run_dir or study / "verified_remote" / "run").resolve()
    allowed = (study / "offline_summary").resolve()
    output = (args.output_dir or allowed).resolve()
    if not output.is_relative_to(allowed) or not output.is_relative_to(ROOT / "results" / STUDY / "offline_summary"):
        raise ValueError("Output must stay under the authorized study offline_summary directory")
    output.mkdir(parents=True, exist_ok=True)
    audit = Audit()
    own_source = audit.text(Path(__file__), "report_python")
    plan = audit.json(study / "baseline_plan.json")
    protocol = audit.json(study / "root_protocol.json")
    if audit.sources[-1]["sha256"] != plan["root_protocol_sha256"]:
        raise ValueError("Frozen protocol SHA mismatch")
    grade_source = audit.text(bundle / "worker_base.py", "frozen_grader_python")
    if audit.sources[-1]["sha256"] != plan["worker_base_sha256"]:
        raise ValueError("Frozen worker_base source SHA mismatch")
    function_names = {"normalize", "canonical", "extract_final", "grade"}
    get_functions = lambda text: {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name in function_names}
    if get_functions(own_source) != get_functions(grade_source):
        raise ValueError("Report grading grammar differs from frozen worker grader")
    dataset = audit.json(bundle / "dataset.json")
    if audit.sources[-1]["sha256"] != plan["dataset_sha256"]:
        raise ValueError("Development dataset SHA mismatch")
    cases = {c["case_id"]: c for c in dataset["cases"]}
    if len(cases) != 560 or any(c["analysis_split"] not in ("train", "validation") for c in cases.values()):
        raise ValueError("Development dataset must contain only the frozen 560 train/validation cases")
    rows, duplicates = unique_rows(audit.jsonl(run / "baseline" / "baseline.jsonl"), lambda r: r["case_id"], audit)
    rows = [scored(r, cases) for r in rows]
    if any(r.get("primary") is not True for r in rows):
        raise ValueError("Baseline primary file contains an extension/nonprimary row")
    complete_path = run / "baseline" / "complete.json"
    complete = audit.json(complete_path) if complete_path.exists() else None
    if complete and complete.get("responses") != len(rows):
        audit.warnings.append("Baseline completion receipt response count differs from recovered rows")
    bsummary, by_world, tsp = baseline_summary(rows, cases, 560, complete)
    bsummary["duplicate_rows_excluded"] = duplicates
    bsummary["state_files_listed"] = len(list((run / "baseline" / "states").glob("*.npz")))
    bsummary["state_payloads_read"] = 0
    baselines = {r["case_id"]: r for r in rows}
    baseline_hash = next(s["sha256"] for s in audit.sources if s["path"] == str((run / "baseline" / "baseline.jsonl").resolve())) if rows else None
    raw_job_path = study / "root_raw_release.json"
    raw_job = audit.json(raw_job_path) if raw_job_path.exists() else {}
    approved_seeds = raw_job.get("world_ids", [])
    if raw_job and (raw_job.get("root_release") is not True or raw_job.get("audit_release") is not True or raw_job.get("baseline_sha256") != baseline_hash):
        raise ValueError("Raw seed release is not approved for these recovered baseline bytes")
    for wid in approved_seeds:
        if wid not in tsp or by_world[wid]["trap"]["analysis_split"] != "train":
            raise ValueError("Released raw seed is not a regraded training TSP")
    grammar, grammar_rows = grammar_diagnostic(run, audit, plan, set(cases), baseline_hash, skip=args.baseline_only)
    panels = {}
    all_generation_rows = []
    def add_panel(name, paths, panel_cases=cases):
        values = []
        for path in paths:
            for row in audit.jsonl(path):
                if row.get("primary") is not True:
                    raise ValueError(f"Nonprimary generation in primary result file {path}")
                row["_panel"] = name
                if path.parent.name.endswith("_continuation"):
                    row["_inferred_mode"] = "continuation"
                elif path.parent.name.endswith("_prefill"):
                    row["_inferred_mode"] = "prefill"
                row = scored(row, panel_cases)
                values.append(row)
        values, repeated = unique_rows(values, lambda r: (r["_source_path"], r.get("probe_id", stable_json([r["case_id"], intervention_name(r), r.get("checkpoint"), r.get("group"), r.get("policy_index"), r.get("policy")]))), audit)
        panels[name] = values
        all_generation_rows.extend(values)
        return repeated
    add_panel("raw", [] if args.baseline_only else [run / "raw" / "results.jsonl"])
    add_panel("raw_continuation", [] if args.baseline_only else [run / "raw" / "decode_results.jsonl"])
    fit = run / "sae_fit"
    fit_dirs = sorted(p for p in fit.iterdir() if p.is_dir()) if fit.exists() and not args.baseline_only else []
    add_panel("sae_fit", [p / name for p in fit_dirs for name in SAE_ACTUAL_FILES])
    add_panel("validation", [] if args.baseline_only else [run / "validation" / "results.jsonl"])
    quality = []
    tf_evidence = []
    phase_completion = {}
    for name in ("raw", "validation"):
        path = run / name / "complete.json"
        phase_completion[name] = audit.json(path) if path.exists() and not args.baseline_only else None
    for p in fit_dirs:
        for name in ("reconstruction_quality.json", "fit_complete.json"):
            path = p / name
            if path.exists():
                quality.append({"site_directory": p.name, "type": name, "recorded": audit.json(path)})
        for name in ("feature_finite_TF.jsonl", "policy_candidates.jsonl"):
            for row in audit.jsonl(p / name):
                tf_evidence.append({"site_directory": p.name, "type": name, **row})
    gates = {}
    gate_dirs = [study, run.parent, *[p.resolve() for p in args.gate_dir]]
    for panel in ("evaluation", "transfer"):
        if args.baseline_only:
            gates[panel] = {"panel": panel, "allowed": False, "status": "not_inspected_baseline_only", "response_files_read": False, "reasons": ["Explicit baseline-only report scope"], "missing_values_are_not_failures": True}
            panels[panel] = []
            continue
        gate, panel_dataset, frozen = validate_gate(panel, run, gate_dirs, audit, plan)
        gates[panel] = gate
        panels[panel] = []
        if not gate["allowed"]:
            continue
        if panel == "transfer" and (not gates["evaluation"]["allowed"] or gates["evaluation"].get("frozen_policy_sha256") != gate["frozen_policy_sha256"]):
            gate.update(allowed=False, status="withheld_pending_valid_gate")
            gate["reasons"].append("Transfer requires the same already validated evaluation frozen-policy gate")
            continue
        panel_cases = {c["case_id"]: c for c in panel_dataset["cases"]}
        if set(panel_cases) & set(cases) or {c["world_id"] for c in panel_cases.values()} & set(by_world):
            raise ValueError("Gated evaluation/transfer overlaps development cases or worlds")
        pb, _ = unique_rows(audit.jsonl(run / panel / "baseline.jsonl"), lambda r: r["case_id"], audit)
        pb = [scored(r, panel_cases) for r in pb]
        if len(pb) != gate["expected_baseline"] or {r["case_id"] for r in pb} != set(panel_cases):
            raise ValueError("Complete gate has incomplete recovered panel baseline")
        panel_base_summary, panel_worlds, panel_tsp = baseline_summary(pb, panel_cases, gate["expected_baseline"], {"TSP_worlds": []})
        panel_base_summary.pop("complete_TSP_claim_agrees", None)
        gate["baseline_summary"] = panel_base_summary
        baselines.update({r["case_id"]: r for r in pb})
        by_world.update(panel_worlds)
        tsp |= panel_tsp
        add_panel(panel, [run / panel / "interventions.jsonl"], panel_cases)
        for row in panels[panel]:
            if row.get("frozen_policy_sha256") != gate["frozen_policy_sha256"] or row.get("policy") not in frozen["policies"]:
                raise ValueError("Evaluation intervention differs from frozen policy")
        labels = {"SAE_fixed", "zero_identity", "reverse_SAE", "norm_matched_fixed_raw", "random_SAE_features_seed17", "random_SAE_features_seed29", "random_SAE_features_seed43"}
        expected_keys = {(stable_json(policy), c["case_id"], label) for policy in frozen["policies"] for c in panel_cases.values() if c["family"] == policy["family"] for label in labels}
        observed_keys = {(stable_json(r["policy"]), r["case_id"], intervention_name(r)) for r in panels[panel]}
        if not observed_keys <= expected_keys:
            raise ValueError("Evaluation contains an unplanned control label or case-policy pair")
        gate["expected_primary_interventions"] = len(expected_keys)
        gate["observed_primary_interventions"] = len(observed_keys)
        gate["unrecovered_primary_interventions"] = len(expected_keys - observed_keys)
        cases.update(panel_cases)
        gate["response_files_read"] = True
        gate["status"] = "complete_frozen_policy_summary" if observed_keys == expected_keys else "complete_receipt_partial_recovered_interventions"

    qa = []
    tf_baselines = {}
    for name in (("runtime_QA.json",) if args.baseline_only else ("runtime_QA.json", "phase_runtime_QA.json")):
        path = run / name
        if not path.exists():
            continue
        record = audit.json(path)
        cid = record.get("case_id", record.get("baseline_reference_case_id"))
        reference = baselines.get(cid)
        item = {"file": name, "case_id": cid, "recorded": record, "identity_comparisons": []}
        for key in ("identity_generation", "zero_continuation_generation"):
            generated = record.get(key)
            if generated and reference:
                item["identity_comparisons"].append({"type": key,
                    "generated_ids_equal_original": generated.get("generated_ids") == reference.get("generated_ids"),
                    "response_equal_original": generated.get("response") == reference.get("response")})
        base_tf = record.get("unmodified_fullanswer_TF", record.get("unmodified_TF"))
        if base_tf and cid:
            tf_baselines[cid] = base_tf["margin"]
            item["zero_TF_margin_differences"] = {k: v["margin"] - base_tf["margin"] for k, v in record.items() if k.startswith("zero_") and isinstance(v, dict) and "margin" in v}
        qa.append(item)
    for row in all_generation_rows:
        if row["case_id"] in tf_baselines and "teacher_forced" in row:
            row["TF_margin_change"] = row["teacher_forced"]["margin"] - tf_baselines[row["case_id"]]

    cell_map = {}
    for row in panels["raw"]:
        key = (row["world_id"], row.get("layer"), row.get("anchor_group"))
        if row["world_id"] not in approved_seeds or row.get("layer") not in plan["raw_grid"]["layers"] or row.get("anchor_group") not in plan["raw_grid"]["groups"]:
            raise ValueError(f"Raw result outside approved grid: {key}")
        cell_map[key] = row
    cells = []
    for wid in approved_seeds:
        for layer in plan["raw_grid"]["layers"]:
            for anchor in plan["raw_grid"]["groups"]:
                r = cell_map.get((wid, layer, anchor))
                cells.append({"world_id": wid, "family": by_world[wid]["trap"]["family"], "layer": layer, "anchor": anchor,
                              "status": "observed" if r else "not_executed_or_not_recovered", "valid_correct": correct(r) if r else None,
                              "outcome": r["regraded"]["outcome"] if r else None,
                              "TF_margin": r.get("teacher_forced", {}).get("margin") if r else None,
                              "plot_code": (2 if correct(r) else 1 if r["revalidated"] else 3) if r else 0})
    raw_grid = {"seed_worlds": approved_seeds, "anchors": plan["raw_grid"]["groups"],
                "inspection_status": "not inspected: baseline-only" if args.baseline_only else "recovered evidence only",
                "expected_cells": len(cells), "observed_cells": len(cell_map), "unobserved_cells": len(cells)-len(cell_map),
                "complete_receipt_present": phase_completion["raw"] is not None, "cells": cells}
    continuation_map = {}
    for row in panels["raw_continuation"]:
        key = (row["world_id"], row.get("layer"))
        if key[0] not in approved_seeds or key[1] not in range(32) or key in continuation_map:
            raise ValueError(f"Continuation result outside unique approved seed/layer grid: {key}")
        continuation_map[key] = row
    continuation_cells = []
    for wid in approved_seeds:
        for layer in range(32):
            r = continuation_map.get((wid, layer))
            continuation_cells.append({"world_id": wid, "layer": layer, "anchor": "prompt_end_continuation",
                                       "status": "observed" if r else "not_executed_or_not_recovered", "valid_correct": correct(r) if r else None,
                                       "outcome": r["regraded"]["outcome"] if r else None,
                                       "TF_margin": r.get("teacher_forced", {}).get("margin") if r else None,
                                       "plot_code": (2 if correct(r) else 1 if r["revalidated"] else 3) if r else 0})
    continuation_grid = {"seed_worlds": approved_seeds, "expected_cells": len(continuation_cells), "observed_cells": len(continuation_map),
                         "unobserved_cells": len(continuation_cells)-len(continuation_map), "cells": continuation_cells,
                         "scope": "Additional continuation grid; not part of primary 512 prefill cells"}
    extensions = []
    extension_paths = [run / "baseline" / "truncation_extensions.jsonl"]
    if not args.baseline_only:
        extension_paths += [run / "raw" / "extensions.jsonl", run / "sae_extensions.jsonl"]
        extension_paths += [run / p / "baseline_extensions.jsonl" for p in ("evaluation", "transfer") if gates[p]["allowed"]]
    for path in extension_paths:
        for row in audit.jsonl(path):
            ext = scored(row, cases)
            ext["excluded_from_primary_metrics"] = True
            extensions.append(ext)
    # Global skip events can reference locked cases; inspect them only after both
    # panel gates have passed, so an unfinished panel cannot leak through this log.
    resource_events = audit.jsonl(run / "resource_not_executed_events.jsonl") if all(g["allowed"] for g in gates.values()) else []
    ledger_path = run / "ledger.json"
    final_ledger = audit.json(ledger_path) if all(g["allowed"] for g in gates.values()) and ledger_path.exists() else None
    grouped = collections.defaultdict(list)
    details = []
    for row in all_generation_rows:
        group = group_metadata(row)
        grouped[stable_json(group)].append(row)
        details.append({"panel": row["_panel"], "world_id": row["world_id"], "case_id": row["case_id"], "role": row["role"],
                        "group": group, "response": row["response"], "regraded": row["regraded"], "revalidated": row["revalidated"],
                        "valid_correct": correct(row), "baseline_TSP": row["world_id"] in tsp,
                        "baseline_same_role": compact_baseline(baselines.get(row["case_id"])),
                        "original_C_T_CF_P": {role: compact_baseline(by_world.get(row["world_id"], {}).get(role)) for role in ROLES},
                        "recorded_generation": row})
    groups = [{"group": json.loads(key), **metrics(rr, baselines, tsp)} for key, rr in sorted(grouped.items())]
    panel_metrics = {name: metrics(values, baselines, tsp) for name, values in panels.items()}
    for name, met in panel_metrics.items():
        met["status"] = gates[name]["status"] if name in gates else "not_inspected_baseline_only" if args.baseline_only else "observed" if panels[name] else "not_executed_or_not_recovered"
    nuisance_coverage = nuisance_policy_summary(tf_evidence, all_generation_rows, grammar, audit)
    summary = {"schema_version": 3, "generated_utc": datetime.now(timezone.utc).isoformat(),
               "scope": protocol["scope"], "model": protocol["model"], "model_revision": protocol["model_revision"],
               "evidence_only_no_policy_selection": True, "baseline_only_scope": args.baseline_only, "baseline": bsummary,
               "baseline_joint": baseline_joint_summary(list(baselines.values())),
               "raw_grid": raw_grid, "raw_continuation_grid": continuation_grid, "panels": panel_metrics, "intervention_groups": groups,
               "extensions": {"observed_auxiliary_rows": len(extensions), "regrading_disagreements": sum(not r["grade_agrees"] for r in extensions),
                              "primary_denominator_contribution": 0,
                              "outcomes": dict(collections.Counter(r["regraded"]["outcome"] for r in extensions)),
                              "invalid_rows": sum(not r["revalidated"] for r in extensions),
                              "by_source_file": dict(collections.Counter(r["_source_path"] for r in extensions)),
                              "skipped_resource_events_observed": len(resource_events),
                              "coverage_note": "Partial secondary diagnostics; no extension rescues a primary64 correction or harm decision."},
               "resource_not_executed_events": resource_events, "final_execution_ledger": final_ledger,
               "SAE_quality_recorded": quality, "TF_only_candidates_and_effects": tf_evidence,
               "grammar_diagnostic": grammar, "nuisance_policy_coverage": nuisance_coverage,
               "identity_QA": qa, "phase_completion_receipts": phase_completion, "gates": gates,
               "generation_regrading_disagreements": sum(not r["grade_agrees"] for r in all_generation_rows),
               "generation_validity_disagreements": sum(not r["valid_agrees"] for r in all_generation_rows),
               "sources": audit.sources, "warnings": audit.warnings,
               "limits": ["Exploratory predesignated context-group split; original bank worlds were previously exposed.",
                          "No held-out fitting/selection, policy recommendation, or fresh-world/generalization claim is made by this tool.",
                          "Absent generation, control, TF, reencoding, reconstruction quality or panel is unavailable, not an observed negative result.",
                          "Repeated layers/anchors/features/doses on the same seeds do not add independent world sample size.",
                          "Source CF/P are not syntax-matched intervention controls.",
                          "SAE quality and hooks are recorded runtime evidence; binary activations/checkpoint weights are not independently recomputed.",
                          "Full-answer TF includes FINAL prefix and EOT; it is separate from actual generation."]}
    pairs = [{"world_id": wid, "baseline_TSP": wid in tsp, "roles": {role: compact_baseline(pair.get(role)) for role in ROLES}} for wid, pair in sorted(by_world.items())]
    write_json(output / "baseline_pairs.json", pairs)
    with (output / "generation_evidence.jsonl").open("w", encoding="utf-8") as handle:
        for item in details:
            handle.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
    with (output / "extension_evidence.jsonl").open("w", encoding="utf-8") as handle:
        for item in extensions:
            handle.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
    with (output / "grammar_evidence.jsonl").open("w", encoding="utf-8") as handle:
        for item in grammar_rows:
            handle.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
    with (output / "raw_grid.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = ["world_id", "family", "layer", "anchor", "status", "valid_correct", "outcome", "TF_margin", "plot_code"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(cells)
    with (output / "raw_continuation_grid.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = ["world_id", "layer", "anchor", "status", "valid_correct", "outcome", "TF_margin", "plot_code"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(continuation_cells)
    summary["figures"] = plot_reports(output, bsummary, raw_grid, continuation_grid, details)
    write_json(output / "source_read_log.json", audit.sources)
    write_json(output / "summary.json", summary)
    (output / "summary.md").write_text(markdown(summary), encoding="utf-8")
    print(json.dumps({"output_dir": str(output), "baseline_primary": len(rows), "baseline_TSP": bsummary["TSP_count"],
                      "raw_observed": len(cell_map), "raw_expected": len(cells), "SAE_actual_generations": len(panels["sae_fit"]),
                      "gates": {k: v["status"] for k, v in gates.items()}, "source_files_opened": len(audit.sources)}, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    main()
