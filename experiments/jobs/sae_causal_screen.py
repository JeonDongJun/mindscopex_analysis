"""Screen all active SAE features, then automatically confirm selected effects.

Selection uses discovery responses only. New seeds and paraphrases remain
development checks, not independent semantic generalization evidence.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.jobs.free_generation_layer_patching import load_pairs, write_json  # noqa: E402
from experiments.jobs.free_generation_sae_falsification import (  # noqa: E402
    feature_edits,
    numeric_controls,
    numeric_response_row,
    strict_numeric_output,
)
from experiments.runners.config import load_toml, run_name, table  # noqa: E402
from mindscopex_analysis.activation_patching import find_text_token_anchor  # noqa: E402
from mindscopex_analysis.cases import LureCase  # noqa: E402
from mindscopex_analysis.generation import (  # noqa: E402
    generate_qwen_text_response,
    prepare_qwen_inputs,
)
from mindscopex_analysis.generation_patching import prefill_state_hook  # noqa: E402
from mindscopex_analysis.models import (  # noqa: E402
    DEFAULT_BLOCK_PATH_TEMPLATE,
    clear_device_cache,
    load_qwen_text_generation_model,
    recommended_dtype_name,
)
from mindscopex_analysis.qwen_scope import encode_qwen_scope_topk, load_qwen_scope_sae  # noqa: E402


def transfer_probes():
    """Prespecified diagnostic variations, not externally validated new CRT items."""
    data = [
        (
            "race_reword",
            "race",
            "You pass the competitor who was running second in a race with no ties. "
            "Immediately afterward, what rank belongs to the competitor you passed?",
            "3",
            "2",
            "competitor you passed",
            "paraphrase",
        ),
        (
            "race_rank_four",
            "race",
            "In a race without ties, you overtake the runner in fourth place. "
            "What position is now held by the runner you passed?",
            "5",
            "4",
            "runner you passed",
            "changed_number",
        ),
        (
            "race_ask_self",
            "race",
            "In a race without ties, you overtake the runner in second place. "
            "What position do you now occupy?",
            "2",
            "3",
            "you now occupy",
            "changed_target",
        ),
        (
            "cat_reword",
            "dead",
            "A cat that was already dead is put into a sealed box. A device has a 50% "
            "chance of releasing poison. Nothing can revive the cat. "
            "What is the probability, in percent, that the cat is alive when the box opens?",
            "0",
            "50",
            "already dead",
            "paraphrase",
        ),
        (
            "cat_poison_75",
            "dead",
            "A cat - it had died that morning - is put into a box. A device has a 75% "
            "chance of releasing lethal poison. What is the probability, in percent, "
            "that the cat is alive when the box opens?",
            "0",
            "25",
            "had died",
            "changed_number",
        ),
        (
            "cat_alive",
            "dead",
            "A healthy cat is alive when put in a box. A device has a 50% chance of "
            "releasing poison, which kills the cat if released. There are no other "
            "causes of death. What is the probability, in percent, that the cat is alive "
            "when the box opens?",
            "50",
            "0",
            "is alive",
            "changed_premise",
        ),
    ]
    cases = []
    anchors = {}
    for name, family, prompt, correct, lure, anchor, kind in data:
        case = LureCase(
            "probe_" + name,
            family,
            prompt + "\nAnswer:",
            correct,
            lure,
            condition=kind,
            note="Development diagnostic; not an independent semantic seed.",
        )
        cases.append(case)
        anchors[case.case_id] = anchor
    return cases, anchors


def anchor_text(case, probe_anchors):
    if case.case_id in probe_anchors:
        return probe_anchors[case.case_id]
    if case.family == "race":
        return (
            "athlete whose position you took" if case.condition == "trap" else "athlete you passed"
        )
    if case.family == "dead":
        return "died"
    if case.family == "numeric_control":
        return next(word for word in ("minus", "plus", "times") if word in case.prompt)
    raise ValueError(f"No semantic anchor for {case.case_id}")


def select_effects(discovery_rows, limit=4):
    groups = defaultdict(list)
    for row in discovery_rows:
        if row["phase"] == "discovery":
            groups[(row["source_case"], row["site"], row["feature_id"])].append(row)
    scored = []
    for (source, site, feature), rows in groups.items():
        scores = {}
        for arm in ("remove_full", "add_source"):
            selected = [r for r in rows if r["arm"] == arm]
            scores[arm] = sum(
                (r["answer_label"] == "correct") - (r["baseline_label"] == "correct")
                for r in selected
            )
        if max(scores.values()) > 0:
            role = "corrective"
            rank = max(scores.values())
        elif scores["remove_full"] < 0:
            role = "protective"
            rank = -scores["remove_full"]
        else:
            continue
        scored.append(
            {
                "source_case": source,
                "site": site,
                "feature_id": feature,
                "role": role,
                "rank": rank,
                "discovery_deltas": scores,
                "source_activation": rows[0]["source_activation"],
            }
        )
    # Reserve up to half the slots for each role; no validation labels are read.
    result = []
    for role in ("corrective", "protective"):
        selected = sorted(
            (r for r in scored if r["role"] == role),
            key=lambda r: (-r["rank"], r["source_case"], r["site"], r["feature_id"]),
        )
        result.extend(selected[: max(1, limit // 2)])
    remaining = sorted(
        (r for r in scored if r not in result),
        key=lambda r: (r["role"] != "corrective", -r["rank"], r["feature_id"]),
    )
    return (result + remaining)[:limit]


def aggregate(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[
            (r["phase"], r["source_case"], r["site"], r["feature_id"], r["case_id"], r["arm"])
        ].append(r)
    return [
        dict(
            zip(("phase", "source_case", "site", "feature_id", "case_id", "arm"), key, strict=True),
            n=len(selected),
            condition=selected[0]["condition"],
            baseline_correct=sum(r["baseline_label"] == "correct" for r in selected),
            correct=sum(r["answer_label"] == "correct" for r in selected),
            lure=sum(r["answer_label"] == "lure" for r in selected),
            lure_to_correct=sum(
                r["baseline_label"] == "lure" and r["answer_label"] == "correct" for r in selected
            ),
            correct_to_wrong=sum(
                r["baseline_label"] == "correct" and r["answer_label"] != "correct"
                for r in selected
            ),
            activation=selected[0]["feature_activation"],
            edit_l2=selected[0]["edit_l2"],
        )
        for key, selected in grouped.items()
    ]


def run(config_path, output_root):
    config = load_toml(config_path)
    pairs = load_pairs(config)
    probes, probe_anchors = transfer_probes()
    cases = [c for pair in pairs for c in pair] + probes + numeric_controls()
    cfg = table(config, "model")
    screen = table(config, "screen")
    gen = table(config, "generation")
    layer = int(cfg["layer"])
    sites = list(screen["sites"])
    fit = [int(s) for s in gen["discovery_seeds"]]
    check = [int(s) for s in gen["confirmation_seeds"]]
    if set(fit) & set(check) or not fit or not check:
        raise ValueError("Discovery and confirmation seeds must be disjoint and nonempty")
    if not sites or set(sites) - {"last", "semantic"} or len(sites) != len(set(sites)):
        raise ValueError("sites must be distinct last/semantic values")
    destination = output_root / run_name(config)
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "config_snapshot.json", config)
    started = time.perf_counter()
    dtype = str(cfg.get("dtype", "auto"))
    model, tokenizer = load_qwen_text_generation_model(
        str(cfg["id"]),
        dtype=recommended_dtype_name() if dtype == "auto" else dtype,
        device_map=cfg.get("device_map", "auto"),
    )
    load_seconds = time.perf_counter() - started
    block = str(cfg.get("block_path_template", DEFAULT_BLOCK_PATH_TEMPLATE))
    rows = []
    baseline = {}
    positions = {}
    states = {}
    lengths = {}
    try:
        model.eval()
        write_json(
            destination / "runtime.json",
            {
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                "model_revision": getattr(model.config, "_commit_hash", None),
                "packages": {
                    p: importlib.metadata.version(p) for p in ("transformers", "accelerate")
                },
            },
        )

        def generate(case, seed):
            return generate_qwen_text_response(
                model,
                tokenizer,
                case,
                model_id=str(cfg["id"]),
                enable_thinking=False,
                system_prompt=str(gen["system_prompt"]),
                max_new_tokens=int(gen["max_new_tokens"]),
                do_sample=True,
                seed=seed,
            )

        for case in cases:
            inputs = prepare_qwen_inputs(
                tokenizer,
                case.prompt,
                system_prompt=str(gen["system_prompt"]),
                enable_thinking=False,
                use_chat_template=True,
            )
            ids = inputs["input_ids"]
            lengths[case.case_id] = int(ids.shape[-1])
            anchor = find_text_token_anchor(tokenizer, ids, anchor_text(case, probe_anchors))
            positions[case.case_id] = {
                "last": lengths[case.case_id] - 1,
                "semantic": anchor.token_index,
                "anchor": anchor.as_row(),
                "input_ids": ids[0].tolist(),
            }
            for site in sites:
                with prefill_state_hook(
                    model,
                    [layer],
                    prompt_length=lengths[case.case_id],
                    token_index=positions[case.case_id][site],
                    block_path_template=block,
                ) as trace:
                    response = generate(case, fit[0])
                states[(case.case_id, site)] = trace.vectors[layer]
                first = numeric_response_row(response)
                if (case.case_id, fit[0]) in baseline:
                    if first["raw_text"] != baseline[(case.case_id, fit[0])]["raw_text"]:
                        raise RuntimeError("Capture-only hook changed output across positions")
                baseline[(case.case_id, fit[0])] = first
            for seed in fit[1:] + check:
                baseline[(case.case_id, seed)] = numeric_response_row(generate(case, seed))
            print(
                f"[baseline] {case.case_id}: "
                + str([baseline[(case.case_id, s)]["answer"] for s in fit + check]),
                flush=True,
            )
        write_json(destination / "baselines.json", list(baseline.values()))
        write_json(destination / "positions.json", positions)
        torch.save(states, destination / "states.pt")
        sae = load_qwen_scope_sae(
            str(screen["sae_repo_id"]), layer, device="cpu", dtype=torch.float32
        )
        keys = list(states)
        with torch.inference_mode():
            values, indices = encode_qwen_scope_topk(
                torch.stack([states[k].float() for k in keys]), sae
            )
        sparse = {
            key: dict(zip(idx.tolist(), val.tolist(), strict=True))
            for key, idx, val in zip(keys, indices, values, strict=True)
        }
        features = [
            {"source_case": trap.case_id, "site": site, "feature_id": f, "source_activation": a}
            for trap, _ in pairs
            for site in sites
            for f, a in sorted(sparse[(trap.case_id, site)].items())
            if a > 0
        ]
        write_json(destination / "scan_universe.json", features)
        write_json(
            destination / "sparse_activations.json",
            [
                {"case_id": case, "site": site, "values": value}
                for (case, site), value in sparse.items()
            ],
        )
        directions = {
            r["feature_id"]: sae.W_dec[:, r["feature_id"]].float().clone() for r in features
        }
        sae = None
        by_id = {case.case_id: case for case in cases}

        def evaluate(case, candidate, arm, replacement, seeds, phase):
            site = candidate["site"]
            own = states[(case.case_id, site)]
            for seed in seeds:
                with prefill_state_hook(
                    model,
                    [layer],
                    prompt_length=lengths[case.case_id],
                    token_index=positions[case.case_id][site],
                    replacements={layer: replacement},
                    block_path_template=block,
                ) as trace:
                    result = numeric_response_row(generate(case, seed))
                original = baseline[(case.case_id, seed)]
                rows.append(
                    {
                        **result,
                        **candidate,
                        "phase": phase,
                        "arm": arm,
                        "layer": layer,
                        "condition": case.condition,
                        "baseline_label": original["answer_label"],
                        "baseline_raw_text": original["raw_text"],
                        "feature_activation": sparse[(case.case_id, site)].get(
                            candidate["feature_id"], 0.0
                        ),
                        "edit_l2": float((replacement.float() - own.float()).norm()),
                        "prefill_patch_count": trace.calls[layer],
                        "strict_numeric_output": strict_numeric_output(result["raw_text"]),
                    }
                )

        for case in cases:
            for site in sites:
                evaluate(
                    case,
                    {
                        "source_case": "identity",
                        "feature_id": -1,
                        "site": site,
                        "source_activation": 0.0,
                    },
                    "self",
                    states[(case.case_id, site)],
                    fit + check,
                    "identity",
                )
        mismatch = sum(r["raw_text"] != r["baseline_raw_text"] for r in rows)
        write_json(destination / "responses.json", rows)
        if mismatch:
            raise RuntimeError(f"Identity controls failed: {mismatch}")
        for index, candidate in enumerate(features):
            case = by_id[candidate["source_case"]]
            own = states[(case.case_id, candidate["site"])]
            edits = feature_edits(
                own,
                directions[candidate["feature_id"]],
                candidate["source_activation"],
                candidate["source_activation"],
                random_seeds=[],
            )
            for arm in ("remove_full", "add_source"):
                evaluate(case, candidate, arm, edits[arm], fit, "discovery")
            if (index + 1) % 10 == 0:
                write_json(destination / "responses.json", rows)
                print(f"[scan] L{layer} {index + 1}/{len(features)} features", flush=True)
        selected = select_effects(rows, limit=int(screen["max_confirmation_candidates"]))
        write_json(destination / "selected_features.json", selected)
        print("[frozen candidates] " + str(selected), flush=True)
        # The next stage starts without releasing/reloading the GPU/model.
        for candidate in selected:
            for case in cases:
                feature = candidate["feature_id"]
                own = states[(case.case_id, candidate["site"])]
                activation = sparse[(case.case_id, candidate["site"])].get(feature, 0.0)
                edits = feature_edits(
                    own,
                    directions[feature],
                    activation,
                    candidate["source_activation"],
                    random_seeds=list(screen["random_seeds"]),
                )
                for arm, replacement in edits.items():
                    evaluate(case, candidate, arm, replacement, check, "confirmation")
                write_json(destination / "responses.json", rows)
            print(
                f"[confirmed] L{layer} {candidate['site']} F{candidate['feature_id']}", flush=True
            )
        write_json(destination / "responses.json", rows)
        summary = {
            "layer": layer,
            "n_cases": len(cases),
            "n_scan_features": len(features),
            "n_selected": len(selected),
            "selected": selected,
            "n_baselines": len(baseline),
            "n_interventions": len(rows),
            "identity_mismatches": mismatch,
            "elapsed_seconds": time.perf_counter() - started,
            "model_load_seconds": load_seconds,
            "generation_seconds": sum(r["elapsed_seconds"] for r in baseline.values())
            + sum(r["elapsed_seconds"] for r in rows),
            "groups": aggregate(rows),
            "interpretation_limit": "Outcome-selected discovery features; confirmation uses "
            "new seeds and diagnostic variants, not independent semantic families. "
            "Semantic numeric controls use the operator token, last-site controls use "
            "last prompt token. No claim of a general intuition mechanism.",
        }
        write_json(destination / "summary.json", summary)
        print(
            f"DONE L{layer}: scan {len(features)}, selected {len(selected)}, rows {len(rows)}",
            flush=True,
        )
        return destination
    finally:
        model = tokenizer = None
        clear_device_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/experiments"))
    args = parser.parse_args()
    run(args.config, args.output_root)
