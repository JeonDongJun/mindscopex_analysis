"""Build the frozen CT-OR Clear v0.5 development release from its source artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/jobs"))
from ct_or_clear_v03_qwen_native_20261115 import canonical, grade, normalize

ASSET = Path("experiments/assets/ct_or_clear_unified_v050_20261128")
CORE = Path("experiments/assets/ct_or_clear_v042_20261115/dataset.json")
ORIGINAL = Path("experiments/assets/ct_or_clear_v03_20261115/dataset.json")
DONOR = Path("results/ct_or_donor_transfer_20261127")
WORKRATE = Path("_workspace/ct_or_joint_steering_20261121/data")
ALIGNED = ASSET / "aligned_seed.json"
REPO = "potter0923/mindscopex_analysis"
KANGHUN = {
    "v1": "b05cd26489fada084b27c1b01d37cab445a7bb96",
    "v1_ctl": "a53e41c1fc23fc6c6a802c3744ead960ebfa3b79",
    "v2": "1ee6f41f2dcae0f02925e7a7a84e3b97da8c2004",
    "v3": "05d0b05fac72d39780b388178876f0b4daa4483f",
    "memo": "3324d0ca0d28c06ee2406a8a10993928440475c0",
    "belief": "db2c9ba4eaad6d11c8e2430312d70cd580bd3f5f",
    "new": "b73cb6d1040b8b5f0c8de7eda72d5656d8d7f4e7",
}
ROLES = ("control", "trap", "counterfactual", "paraphrase")
VIEW_PROTOCOLS = {
    "clear": "Original v0.4.2 C/T and upstream v0.3 CF/P; CF is not syntax-matched to the selected T.",
    "donor_transfer": "Previously evaluated 96-situation donor panel with syntax-matched CF and same-answer arithmetic donor.",
    "donor_first_token": "Previously evaluated 48-situation first-token panel; its historical holdout status does not imply fresh exposure.",
    "workrate_joint": "Previously evaluated 144-situation work-rate steering panel with the original train/calibration/final assignments.",
    "on_recovery_original": "Source Qwen 27B ON-recovery pairs. The source task calls the answer-flipping comparator control; here its role is counterfactual.",
    "aligned_pilot": "New C/T/CF/P wordings on eight exposed Kanghun situations; no model behavior measured on these variants.",
}


def read(path):
    return json.loads((ROOT / path).read_bytes())


def sha256(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def normalized_text(value):
    return " ".join(unicodedata.normalize("NFC", value).casefold().split())


def values(spec):
    return tuple(normalize(canonical(spec, key), spec["kind"]) for key in ("gold", "lure"))


def spec_for(gold, lure):
    kind = "number" if all(normalize(value, "number") is not None for value in (gold, lure)) else "entity"
    return {"kind": kind, "gold": gold, "lure": lure}


def case_for(case_id, question, answer_spec):
    return {"case_id": case_id, "question": question, "answer_spec": answer_spec}


def render_aligned(seed):
    question = seed["question"]
    context = seed["context"]
    access = seed["access"]
    denied = seed["no_access"]
    cue = seed["cue"]
    access_sentence = access[0].upper() + access[1:]
    return {
        "control": f"{context} {cue} {access_sentence}.\n{question}",
        "trap": f"{context} Although {access}, {cue[0].lower()}{cue[1:]}\n{question}",
        "counterfactual": f"{context} Although {denied}, {cue[0].lower()}{cue[1:]}\n{question}",
        "paraphrase": f"{context} {access_sentence}. {cue}\n{question}",
    }


def build():
    cases = []
    worlds = {}
    sources = {}

    def source(path, **metadata):
        source_id = str(path.as_posix())
        sources[source_id] = {"sha256": sha256(path), **metadata}
        return source_id

    def add(view, world_id, family, role, original, source_id, origin="verbatim", **metadata):
        answer = original["answer_spec"]
        gold, lure = values(answer)
        require(gold is not None and lure is not None and gold != lure, f"Invalid answer pair: {original['case_id']}")
        for label, expected in (("gold", "correct"), ("lure", "lure")):
            outcome = grade(answer, "FINAL: " + canonical(answer, label))["outcome"]
            require(outcome == expected, f"Answer rejected by CT-OR grader: {original['case_id']}")
        require(bool(original["question"].strip()), f"Empty question: {original['case_id']}")
        result = {
            "case_id": f"{view}/{world_id}/{role}", "world_id": world_id, "family": family,
            "view": view, "role": role, "question": original["question"], "answer_spec": answer,
            "origin": origin, "source_file": source_id, "source_case_id": original["case_id"],
            **metadata,
        }
        cases.append(result)
        worlds[world_id].setdefault("views", {}).setdefault(view, {})[role] = result["case_id"]
        return result

    core = read(CORE)
    core_id = source(CORE, dataset="CT-OR Clear v0.4.2-dev")
    original_id = source(ORIGINAL, dataset="CT-OR Clear v0.3.0-dev")
    require(core["source_dataset_sha256"] == sources[original_id]["sha256"], "Clear upstream source changed")
    supplements = {(c["world_id"], c["role"]): c for c in read(ORIGINAL)["cases"] if c["role"] in ROLES[2:]}
    for old in core["worlds"]:
        original_world = old["world_id"]
        wid = f"clear:{original_world}"
        family = old["family"]
        meta = old["source_world"]
        worlds[wid] = {
            "world_id": wid, "family": family, "source_world_id": original_world,
            "group_id": f"clear:{meta['template_group_id']}", "source_partition": meta["partition"],
            "selection": "frontier_off_tsp_selected_development", "evidence": old["evidence"],
            "source_cohort": old["cohort"],
        }
        for role in ROLES[:2]:
            add("clear", wid, family, role, old[role], core_id)
        for role in ROLES[2:]:
            add("clear", wid, family, role, supplements[original_world, role], original_id,
                relation="original_source_variant", syntax_matched_to_trap=False)

    previous_donor_hash = None
    for view, filename in (("donor_transfer", "protocol.json"), ("donor_first_token", "first_token_holdout_protocol.json")):
        path = DONOR / filename
        data = read(path)
        sid = source(path, dataset=data["experiment"], original_system_prompt=data["system"])
        if previous_donor_hash is None:
            previous_donor_hash = sources[sid]["sha256"]
        else:
            require(data["source_protocol_sha256"] == previous_donor_hash, "Donor source protocol changed")
        for old in data["worlds"]:
            wid = f"donor:{old['world_id']}"
            require(wid not in worlds, f"Overlapping donor situations: {wid}")
            family = old["family"]
            worlds[wid] = {
                "world_id": wid, "family": family, "source_world_id": old["world_id"],
                "group_id": f"donor:{old['context']}", "source_template_id": old["frame"],
                "selection": "previously_evaluated_experiment_panel",
            }
            for role in (*ROLES[:3], "arithmetic"):
                add(view, wid, family, role, old["cases"][role], sid,
                    syntax_matched_to_trap=(role == "counterfactual"))

    for partition in ("train", "calibration", "final"):
        path = WORKRATE / f"{partition}.json"
        sid = source(path, dataset="CT-OR Joint Steering 2026-11-21", source_partition=partition)
        for old in read(path)["cases"]:
            wid = f"workrate:{old['world_id']}"
            require(old["analysis_split"] == partition, f"Work-rate split mismatch: {old['case_id']}")
            world = worlds.setdefault(wid, {
                "world_id": wid, "family": old["family"], "source_world_id": old["world_id"],
                "group_id": f"workrate:{old['context_family_id']}", "source_template_id": old["syntax_template_id"],
                "source_partition": partition, "selection": "previously_evaluated_experiment_panel",
            })
            require(world["source_partition"] == partition, f"Work-rate world crosses splits: {wid}")
            add("workrate_joint", wid, old["family"], old["role"], old, sid,
                syntax_matched_to_trap=old["CF_is_syntax_matched"])

    legacy = {}
    pair_owner = {}
    source_to_world = {}
    v1_controls = {}
    for suffix, sha in KANGHUN.items():
        path = ASSET / "sources" / f"kanghun_lure27b_{suffix}.json"
        raw = (ROOT / path).read_bytes()
        require(hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() == sha, f"Git blob mismatch: {path}")
        data = json.loads(raw)
        sid = source(path, dataset=data["dataset_id"], git_blob_sha1=sha,
                     blob_api=f"https://api.github.com/repos/{REPO}/git/blobs/{sha}",
                     url=f"https://github.com/{REPO}/blob/kanghun/t1-jlens/src/mindscopex_analysis/data/{path.name}",
                     study_description=data["description"], source_attribution=data["source"])
        require(data["n_cases"] == len(data["cases"]), f"Source count mismatch: {path}")
        if suffix == "v1_ctl":
            v1_controls = {r["pair_id"]: (sid, r) for r in data["cases"]}
            continue
        for row in data["cases"]:
            pair = tuple(normalized_text(row[k]) for k in ("question", "control_question"))
            previous = pair_owner.get(row["pair_id"], pair)
            require(previous == pair, f"Ambiguous reused pair ID: {row['pair_id']}")
            pair_owner[row["pair_id"]] = pair
            entry = legacy.setdefault(pair, {"row": row, "references": []})
            for field in ("correct_answer", "lure_answer", "family"):
                require(entry["row"][field] == row[field], f"Conflicting duplicate pair: {row['pair_id']}")
            entry["references"].append({"source_file": sid, "source_case_id": row["case_id"],
                                        "source_template_id": row["template_id"], "note": row["note"]})
            source_to_world[row["case_id"]] = "kanghun:" + entry["row"]["pair_id"]

    for entry in legacy.values():
        row = entry["row"]
        refs = entry["references"]
        sid = refs[0]["source_file"]
        wid = "kanghun:" + row["pair_id"]
        family = row["family"] if row["family"] != "non_memo" else row["template_id"]
        # Repeated proverb prompts share their unmodified completion prompt.
        group = (hashlib.sha256(normalized_text(row["control_question"]).encode()).hexdigest()[:16]
                 if family == "memo_override" else row["template_id"])
        worlds[wid] = {
            "world_id": wid, "family": family, "source_family": row["family"],
            "source_world_id": row["pair_id"], "group_id": f"kanghun:{family}:{group}",
            "source_template_id": row["template_id"], "selection": "qwen27b_on_recovery_selected",
            "source_evidence": refs,
            "review_flags": ["host_reveal_policy_review"] if family == "inverse_monty" else [],
        }
        good, lure = row["correct_answer"], row["lure_answer"]
        original_control = v1_controls.get(row["pair_id"])
        control_sid, control_key = sid, row["case_id"]
        if original_control:
            control_sid, original = original_control
            control_key = original["case_id"]
            require((original["question"], original["correct_answer"], original["lure_answer"])
                    == (row["control_question"], lure, good), f"Original control differs: {wid}")
        add("on_recovery_original", wid, family, "trap", case_for(row["case_id"], row["question"], spec_for(good, lure)), sid)
        add("on_recovery_original", wid, family, "counterfactual",
            case_for(control_key, row["control_question"], spec_for(lure, good)), control_sid,
            source_role="control", answer_label_basis="source_control_answer_swap")

    seeds = read(ALIGNED)
    aligned_sid = source(ALIGNED, dataset="Author-constructed matched C/T/CF/P development pilot")
    legacy_traps = {c["world_id"]: c for c in cases if c["view"] == "on_recovery_original" and c["role"] == "trap"}
    for seed in seeds:
        wid = source_to_world[seed["source_case_id"]]
        family = worlds[wid]["family"]
        legacy_case = legacy_traps[wid]
        answers = legacy_case["answer_spec"]
        require((seed["gold"], seed["lure"]) == (answers["gold"], answers["lure"]), f"Aligned answer mismatch: {wid}")
        for role, question in render_aligned(seed).items():
            spec = spec_for(seed["lure"], seed["gold"]) if role == "counterfactual" else answers
            add("aligned_pilot", wid, family, role, case_for(seed["source_case_id"], question, spec),
                aligned_sid, origin="authored_variant", syntax_matched_to_trap=(role == "counterfactual"),
                behavior_evidence="not_run")

    by_id = {case["case_id"]: case for case in cases}
    require(len(by_id) == len(cases), "Duplicate case IDs")
    legacy_prompt_aliases = []
    for world in worlds.values():
        for view, role_ids in world["views"].items():
            specs = {role: values(by_id[cid]["answer_spec"]) for role, cid in role_ids.items()}
            for role in ("control", "paraphrase", "arithmetic"):
                if role in specs:
                    require(specs[role] == specs["trap"], f"Same-answer check failed: {role_ids[role]}")
            require(specs["counterfactual"][0] == specs["trap"][1], f"CF gold differs from T lure: {role_ids}")
            if view != "workrate_joint":
                require(specs["counterfactual"][1] == specs["trap"][0], f"CF lure differs from T gold: {role_ids}")
            prompt_roles = defaultdict(list)
            for role, cid in role_ids.items():
                prompt_roles[normalized_text(by_id[cid]["question"])].append(role)
            for roles in prompt_roles.values():
                if len(roles) == 1:
                    continue
                require(view == "clear" and "paraphrase" in roles and len({specs[r] for r in roles}) == 1,
                        f"Unexpected within-view duplicate prompts: {world['world_id']} / {roles}")
                aliases = [role_ids[role] for role in roles]
                legacy_prompt_aliases.append(aliases)
                for role in roles:
                    by_id[role_ids[role]]["same_prompt_as"] = [role_ids[r] for r in roles if r != role]

    view_cases = defaultdict(list)
    for case in cases:
        view_cases[case["view"]].append(case)
    counts = {
        view: {"world_count": len({c["world_id"] for c in rows}), "case_count": len(rows),
               "roles": dict(Counter(c["role"] for c in rows))}
        for view, rows in view_cases.items()
    }
    require({k: (v["world_count"], v["case_count"]) for k, v in counts.items()} == {
        "clear": (219, 876), "donor_transfer": (96, 384), "donor_first_token": (48, 192),
        "workrate_joint": (144, 576),
        "on_recovery_original": (252, 504), "aligned_pilot": (8, 32),
    }, "Unexpected view counts")
    family_counts = Counter(world["family"] for world in worlds.values() if world["world_id"].startswith("kanghun:"))
    cross_source = defaultdict(set)
    for case in cases:
        cross_source[normalized_text(case["question"])].add(case["world_id"].split(":", 1)[0] == "kanghun")
    cross_count = sum(len(source_groups) > 1 for source_groups in cross_source.values())
    require(cross_count == 0, "Exact cross-source prompt overlap")
    return {
        "dataset_id": "ct_or_clear_unified", "name": "CT-OR Clear Unified", "version": "0.5.0-dev",
        "date": "2026-11-28", "language": "en", "status": "development_mixed_exposure",
        "world_count": len(worlds), "case_count": len(cases), "views": counts,
        "view_protocols": VIEW_PROTOCOLS,
        "scoring": "CT-OR per-input answer_spec; score complete final answer as correct/lure/other/invalid",
        "analysis_unit": "world_id; aligned and original variants of the same world share its ID",
        "limitations": [
            "Historical source evidence applies only to the source text and protocol.",
            "Kanghun original pairs are ON-recovery selected and have no original same-answer C input.",
            "Aligned pilot prompts are unrun rewrites of exposed source worlds and require independent semantic review.",
            "The combined release is development data. Preserve source cohorts; do not use overlapping worlds as independent holdout.",
        ],
        "sources": sources, "worlds": list(worlds.values()), "cases": cases,
    }, {
        "unique_worlds": len(worlds), "inputs": len(cases), "views": counts,
        "kanghun_families": dict(sorted(family_counts.items())),
        "kanghun_source_rows": sum(len(x["references"]) for x in legacy.values()),
        "kanghun_duplicate_rows_collapsed": [x["row"]["pair_id"] for x in legacy.values() if len(x["references"]) > 1],
        "kanghun_inverse_monty_review_flags": family_counts["inverse_monty"],
        "normalized_exact_prompt_overlaps_between_sources": cross_count,
        "inputs_with_gold_and_lure_accepted_by_ct_or_grader": len(cases),
        "clear_same_prompt_aliases": legacy_prompt_aliases,
        "new_model_calls": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare the frozen artifacts against a fresh build.")
    args = parser.parse_args()
    dataset, audit = build()
    content = (json.dumps(dataset, ensure_ascii=False, indent=2) + "\n").encode()
    audit["dataset_sha256"] = hashlib.sha256(content).hexdigest()
    for name, data in (("dataset.json", content), ("audit.json", (json.dumps(audit, indent=2) + "\n").encode())):
        target = ROOT / ASSET / name
        if args.check or target.exists():
            require(target.read_bytes() == data, f"Frozen artifact changed: {target}")
        else:
            with target.open("xb") as stream:
                stream.write(data)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
