"""Repeated free-answer tests of bidirectional, whole-residual state exchange.

No answer choices are supplied. This is a development localization experiment,
not a reusable steering vector or independent held-out confirmation.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.runners.config import load_toml, run_name, table  # noqa: E402
from mindscopex_analysis.generation import (  # noqa: E402
    generate_qwen_text_response,
    prepare_qwen_inputs,
)
from mindscopex_analysis.generation_patching import (  # noqa: E402
    norm_matched_random_state,
    prefill_state_hook,
)
from mindscopex_analysis.lure_datasets import lure_dataset_cases  # noqa: E402
from mindscopex_analysis.models import (  # noqa: E402
    DEFAULT_BLOCK_PATH_TEMPLATE,
    clear_device_cache,
    load_qwen_text_generation_model,
    recommended_dtype_name,
)


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_pairs(config: dict[str, Any]) -> list[tuple[Any, Any]]:
    dataset = table(config, "dataset")
    cases = lure_dataset_cases(str(dataset["id"]))
    pair_ids = list(dataset["pair_ids"])
    if not pair_ids or len(pair_ids) != len(set(pair_ids)):
        raise ValueError("pair_ids must be unique and nonempty")
    pairs = []
    for pair_id in pair_ids:
        pair = []
        for condition in ("trap", "clean"):
            found = [c for c in cases if c.pair_id == pair_id and c.condition == condition]
            if len(found) != 1:
                raise ValueError(f"need exactly one {condition} for {pair_id}")
            pair.append(found[0])
        if any(getattr(pair[0], k).strip() != getattr(pair[1], k).strip()
               for k in ("correct_answer", "lure_answer")):
            raise ValueError("trap/clean must have the same answer contrast")
        pairs.append(tuple(pair))
    return pairs


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["pair_id"], row["condition"], row["layer"], row["arm"])].append(row)
    output = []
    for (pair_id, condition, layer, arm), selected in groups.items():
        output.append({
            "pair_id": pair_id, "condition": condition, "layer": layer, "arm": arm,
            "n": len(selected),
            "correct": sum(r["answer_label"] == "correct" for r in selected),
            "lure": sum(r["answer_label"] == "lure" for r in selected),
            "baseline_lure": sum(r["baseline_label"] == "lure" for r in selected),
            "lure_to_correct": sum(r["baseline_label"] == "lure" and
                                   r["answer_label"] == "correct" for r in selected),
            "correct_to_lure": sum(r["baseline_label"] == "correct" and
                                   r["answer_label"] == "lure" for r in selected),
            "raw_text_changed": sum(r["raw_text"] != r["baseline_raw_text"] for r in selected),
            "protocol_errors": sum(r["thinking_protocol_ok"] is not True for r in selected),
            "format_errors": sum(not r["final_answer_format_ok"] for r in selected),
            "truncated": sum(r["hit_max_tokens"] for r in selected),
            "seconds": round(sum(r["elapsed_seconds"] for r in selected), 3),
        })
    return output


def run(config_path: Path, output_root: Path) -> Path:
    config = load_toml(config_path)
    pairs = load_pairs(config)
    model_cfg = table(config, "model")
    model_id = str(model_cfg["id"])
    layers = [int(x) for x in model_cfg["layers"]]
    generation = table(config, "generation")
    seeds = [int(x) for x in generation["seeds"]]
    if not layers or not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("nonempty layers and unique seeds required")
    system_prompt = str(generation["system_prompt"])
    block_path = str(model_cfg.get("block_path_template", DEFAULT_BLOCK_PATH_TEMPLATE))
    run_dir = output_root / run_name(config)
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "config_snapshot.json", config)
    started = time.perf_counter()
    dtype = str(model_cfg.get("dtype", "auto"))
    model, tokenizer = load_qwen_text_generation_model(
        model_id, dtype=recommended_dtype_name() if dtype == "auto" else dtype,
        device_map=model_cfg.get("device_map", "auto"),
    )
    load_seconds = time.perf_counter() - started
    rows = []
    baselines = []
    try:
        model.eval()

        def generate(case, seed):
            return generate_qwen_text_response(
                model, tokenizer, case, model_id=model_id, enable_thinking=False,
                system_prompt=system_prompt, max_new_tokens=int(generation["max_new_tokens"]),
                do_sample=True, seed=seed,
            )

        for pair_index, pair in enumerate(pairs):
            states = {}
            lengths = {}
            baseline_by_key = {}
            for case in pair:
                inputs = prepare_qwen_inputs(
                    tokenizer, case.prompt, system_prompt=system_prompt,
                    enable_thinking=False, use_chat_template=True,
                )
                lengths[case.condition] = int(inputs["input_ids"].shape[-1])
                with prefill_state_hook(
                    model, layers, prompt_length=lengths[case.condition],
                    block_path_template=block_path,
                ) as trace:
                    first = generate(case, seeds[0])
                states[case.condition] = trace.vectors
                for seed in seeds:
                    result = first if seed == seeds[0] else generate(case, seed)
                    baseline_by_key[(case.condition, seed)] = result
                    baselines.append({**result.as_dict(), "pair_id": case.pair_id,
                                      "condition": case.condition})
                write_json(run_dir / "baselines.json", baselines)
                print(f"[baseline] {case.case_id}: " + ", ".join(
                    f"{s}={baseline_by_key[(case.condition, s)].answer}"
                    for s in seeds), flush=True)
            for case in pair:
                donor_condition = "clean" if case.condition == "trap" else "trap"
                for layer in layers:
                    own = states[case.condition][layer]
                    donor = states[donor_condition][layer]
                    replacements = {
                        "self": own,
                        "swap": donor,
                        "random": norm_matched_random_state(
                            own, donor, seed=20261004 + pair_index * 1000 + layer),
                    }
                    for arm, replacement in replacements.items():
                        for seed in seeds:
                            with prefill_state_hook(
                                model, [layer], prompt_length=lengths[case.condition],
                                replacements={layer: replacement}, block_path_template=block_path,
                            ) as trace:
                                edited = generate(case, seed)
                            baseline = baseline_by_key[(case.condition, seed)]
                            rows.append({
                                **edited.as_dict(), "pair_id": case.pair_id,
                                "condition": case.condition, "layer": layer, "arm": arm,
                                "donor_condition": donor_condition if arm == "swap" else None,
                                "baseline_label": baseline.answer_label,
                                "baseline_answer": baseline.answer,
                                "baseline_raw_text": baseline.raw_text,
                                "prefill_patch_count": trace.calls[layer],
                                "replacement_l2": float((replacement.float() - own.float()).norm()),
                            })
                        write_json(run_dir / "responses.json", rows)
                        write_json(run_dir / "group_summary.json", summarize(rows))
                        print(f"[patch] {case.condition} L{layer} {arm}: " + ", ".join(
                            f"{r['seed']}={r['answer']}" for r in rows[-len(seeds):]), flush=True)
        summary = {
            "model_id": model_id, "n_semantic_pairs": len(pairs), "n_baselines": len(baselines),
            "n_interventions": len(rows), "layers_zero_based": layers,
            "model_load_seconds": round(load_seconds, 3),
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "identity_mismatches": sum(r["arm"] == "self" and
                                       r["raw_text"] != r["baseline_raw_text"] for r in rows),
            "groups": summarize(rows),
            "interpretation_limit": "Development pairs; answer-aware whole-state exchange. "
            "Not SAE/J-Lens feature suppression or evidence for a general intuition feature. "
            "One random direction per layer/pair is only a pilot control. Seeds are not items.",
        }
        write_json(run_dir / "summary.json", summary)
        print(f"DONE {len(rows)} interventions, identity mismatches="
              f"{summary['identity_mismatches']}", flush=True)
        return run_dir
    finally:
        model = tokenizer = None
        clear_device_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/experiments"))
    args = parser.parse_args()
    run(args.config, args.output_root)
