"""Exploratory J-Lens readouts across quality-tiered reasoning-lure datasets.

This job reuses a frozen lens. It records unspoken top-token candidates as well
as answer margins, but neither is interpreted as a causal feature. Dataset
conditions and independence units are explicit in the TOML configuration.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from experiments.jobs.jacobian_lens_crt import (  # noqa: E402
    _decode_token,
    _readout_condition,
    _top_tokens,
)
from experiments.runners.config import load_toml, run_name, table  # noqa: E402
from mindscopex_analysis.activation_patching import find_text_token_anchor  # noqa: E402
from mindscopex_analysis.generation import prepare_qwen_inputs  # noqa: E402
from mindscopex_analysis.lure_datasets import load_lure_dataset  # noqa: E402
from mindscopex_analysis.models import (  # noqa: E402
    clear_device_cache,
    load_qwen_text_generation_model,
    recommended_dtype_name,
    use_fp32_output_head,
)
from mindscopex_analysis.prompts import CRT_FINAL_ANSWER_SYSTEM_PROMPT  # noqa: E402


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def select_cases(specs: list[dict[str, Any]], *, seed: int) -> list[tuple[Any, dict[str, Any]]]:
    """Sample logical pairs, then keep their requested condition variants together."""

    selected: list[tuple[Any, dict[str, Any]]] = []
    for spec in specs:
        dataset_id = str(spec["id"])
        conditions = tuple(str(value) for value in spec["conditions"])
        limit = int(spec.get("max_pairs_per_family", 0))
        cases = load_lure_dataset(dataset_id)
        groups: dict[str, dict[str, list[Any]]] = defaultdict(lambda: defaultdict(list))
        for case in cases:
            if case.condition in conditions:
                groups[case.family][case.pair_id or case.case_id].append(case)
        chosen = 0
        for family, pairs in sorted(groups.items()):
            keys = sorted(
                pairs,
                key=lambda key: hashlib.sha256(
                    f"{seed}:{dataset_id}:{family}:{key}".encode()
                ).hexdigest(),
            )
            for pair_id in keys[:limit or None]:
                for case in sorted(pairs[pair_id], key=lambda row: row.case_id):
                    selected.append((case, {
                        "dataset": dataset_id,
                        "tier": str(spec["tier"]),
                        "comparison": str(spec["comparison"]),
                        "pair_id": pair_id,
                        "family": family,
                        "condition": case.condition,
                    }))
                    chosen += 1
        if chosen == 0:
            raise ValueError(f"no selected cases for {dataset_id} / {conditions}")
    return selected


def _unlabeled_readout(
    lens: Any, lens_model: Any, tokenizer: Any, case: Any,
    *, source_layers: tuple[int, ...], positions: tuple[int, ...], top_k: int,
    use_chat_template: bool,
) -> list[dict[str, Any]]:
    """Read premise-rejection cases without inventing correct/lure answer tokens."""

    import jlens

    input_tokenizer = tokenizer if use_chat_template else getattr(tokenizer, "tokenizer", tokenizer)
    inputs = prepare_qwen_inputs(
        input_tokenizer, case.prompt,
        system_prompt=CRT_FINAL_ANSWER_SYSTEM_PROMPT if use_chat_template else "",
        enable_thinking=False, use_chat_template=use_chat_template,
    )
    input_ids = inputs["input_ids"].to(lens_model.input_device)
    anchor = find_text_token_anchor(tokenizer, input_ids, "Answer:").token_index
    absolute_positions = [anchor + position for position in positions]
    if any(position < 0 or position >= input_ids.shape[-1] for position in absolute_positions):
        raise ValueError(f"invalid readout position for {case.case_id}")
    with torch.no_grad(), jlens.ActivationRecorder(
        lens_model.layers, at=list(source_layers)
    ) as recorder:
        lens_model.forward(input_ids)
        activations = {layer: recorder.activations[layer].detach() for layer in source_layers}
    rows: list[dict[str, Any]] = []
    for layer in source_layers:
        jacobian = lens.jacobians[layer].to(
            device=activations[layer].device, dtype=torch.float32
        )
        for relative, absolute in zip(positions, absolute_positions, strict=True):
            residual = activations[layer][0, absolute].float()
            j_logits = lens_model.unembed(residual @ jacobian.T).float().cpu()
            raw_logits = lens_model.unembed(residual).float().cpu()
            rows.append({
                "case_id": case.case_id,
                "family": case.family,
                "condition": case.condition,
                "layer": layer,
                "position": relative,
                "absolute_position": absolute,
                "source_token": _decode_token(tokenizer, int(input_ids[0, absolute].item())),
                "j_top_tokens": _top_tokens(tokenizer, j_logits, top_k),
                "logit_top_tokens": _top_tokens(tokenizer, raw_logits, top_k),
            })
    return rows


def novel_terms(raw_tokens: str, case: Any) -> list[str]:
    """Loose descriptive filter; not a validated intermediate-concept label."""

    source = (case.prompt + " " + CRT_FINAL_ANSWER_SYSTEM_PROMPT).casefold()
    answers = (case.correct_answer + " " + case.lure_answer).casefold()
    result: list[str] = []
    for raw in json.loads(raw_tokens):
        word = str(raw).strip().casefold()
        if (len(word) >= 3 and re.search(r"[a-z가-힣0-9]", word)
                and word not in source and word not in answers):
            result.append(word)
    return result


def summarize(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str, str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (
            row["dataset"], row["family"], row["condition"],
            int(row["layer"]), int(row["position"]),
        )
        grouped[key].append(row)
    summaries: list[dict[str, Any]] = []
    for key, group in sorted(grouped.items()):
        valid = [row for row in group if row.get("final_choice_margin") is not None]
        frequencies = Counter(
            term for row in group for term in json.loads(row["j_novel_terms"])
        )
        summaries.append({
            "dataset": key[0], "family": key[1], "condition": key[2],
            "layer": key[3], "position": key[4], "n_cases": len(group),
            "n_choice_lure": sum(float(row["final_choice_margin"]) > 0 for row in valid),
            "n_choice_scored": len(valid),
            "mean_j_margin": (
                sum(float(row["j_margin"]) for row in valid) / len(valid) if valid else None
            ),
            "top_novel_j_terms": frequencies.most_common(12),
        })

    paired: dict[tuple[str, str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["comparison"] == "same_answer" and row.get("j_margin") is not None:
            paired[(row["dataset"], row["pair_id"], row["layer"], row["position"])].append(row)
    deltas: list[dict[str, Any]] = []
    for key, group in sorted(paired.items()):
        if len(group) != 2:
            continue
        conditions = {row["condition"]: row for row in group}
        # The TOML order determines which wording is the trap condition.
        trap_name = group[0]["trap_condition"]
        clean_name = group[0]["clean_condition"]
        if trap_name not in conditions or clean_name not in conditions:
            continue
        trap, clean = conditions[trap_name], conditions[clean_name]
        if (trap["correct_answer"], trap["lure_answer"]) != (
            clean["correct_answer"], clean["lure_answer"]
        ):
            raise ValueError(f"same-answer pair changes answers: {key}")
        deltas.append({
            "dataset": key[0], "pair_id": key[1], "family": trap["family"],
            "layer": key[2], "position": key[3],
            "trap_j_margin": trap["j_margin"], "clean_j_margin": clean["j_margin"],
            "delta_j_margin": float(trap["j_margin"]) - float(clean["j_margin"]),
            "delta_logit_margin": (
                float(trap["logit_lens_margin"]) - float(clean["logit_lens_margin"])
            ),
            "trap_final_margin": trap["final_choice_margin"],
            "clean_final_margin": clean["final_choice_margin"],
            "delta_final_margin": (
                float(trap["final_choice_margin"]) - float(clean["final_choice_margin"])
            ),
            "trap_j_novel_terms": trap["j_novel_terms"],
            "clean_j_novel_terms": clean["j_novel_terms"],
        })
    return summaries, deltas


def run(config_path: Path, output_root: Path) -> Path:
    import jlens

    config = load_toml(config_path)
    run_dir = output_root / run_name(config)
    run_dir.mkdir(parents=True, exist_ok=True)
    lens_cfg = table(config, "lens")
    probe_cfg = table(config, "probe")
    prompt_format = str(probe_cfg.get("prompt_format", "chat"))
    if prompt_format not in {"chat", "plain"}:
        raise ValueError("[probe].prompt_format must be chat or plain")
    use_chat_template = prompt_format == "chat"
    specs = config.get("datasets")
    if not isinstance(specs, list) or not specs:
        raise ValueError("config requires [[datasets]] entries")
    selected = select_cases(specs, seed=int(probe_cfg.get("seed", 42)))
    _write_json(run_dir / "selected_cases.json", [
        {"case_id": case.case_id, **metadata} for case, metadata in selected
    ])
    source_layers = tuple(int(value) for value in lens_cfg["source_layers"])
    positions = tuple(int(value) for value in lens_cfg["positions"])
    lens = jlens.JacobianLens.load(str(lens_cfg["artifact_path"]))
    if lens.n_prompts != int(lens_cfg["fit_prompts"]) or lens.source_layers != list(source_layers):
        raise ValueError("frozen J-Lens metadata does not match config")
    model_ids = table(config, "model")["ids"]
    if not isinstance(model_ids, list) or len(model_ids) != 1:
        raise ValueError("[model].ids must contain exactly one model")
    dtype = str(table(config, "model").get("dtype", "auto"))
    dtype = recommended_dtype_name() if dtype == "auto" else dtype
    model, tokenizer = load_qwen_text_generation_model(
        str(model_ids[0]), dtype=dtype, device_map="auto"
    )
    started = time.time()
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    try:
        lens_model = jlens.from_hf(
            model, getattr(tokenizer, "tokenizer", tokenizer), force_bos=False
        )
        if lens_model.d_model != lens.d_model:
            raise ValueError("frozen lens is incompatible with model")
        use_fp32_output_head(model)
        for index, (case, metadata) in enumerate(selected, start=1):
            try:
                if case.correct_answer and case.lure_answer:
                    case_rows, _ = _readout_condition(
                        lens, lens_model, tokenizer, case, condition="hostile",
                        source_layers=source_layers, positions=positions,
                        system_prompt=(
                            CRT_FINAL_ANSWER_SYSTEM_PROMPT if use_chat_template else ""
                        ),
                        top_k=int(lens_cfg.get("top_k", 20)),
                        use_chat_template=use_chat_template,
                    )
                else:
                    case_rows = _unlabeled_readout(
                        lens, lens_model, tokenizer, case,
                        source_layers=source_layers, positions=positions,
                        top_k=int(lens_cfg.get("top_k", 20)),
                        use_chat_template=use_chat_template,
                    )
            except ValueError as exc:
                errors.append({"case_id": case.case_id, "error": str(exc)})
                continue
            spec = next(entry for entry in specs if entry["id"] == metadata["dataset"])
            for row in case_rows:
                row.update(metadata)
                row["trap_condition"] = str(spec["conditions"][0])
                row["clean_condition"] = (
                    str(spec["conditions"][1]) if len(spec["conditions"]) > 1 else ""
                )
                row["j_novel_terms"] = json.dumps(
                    novel_terms(row["j_top_tokens"], case), ensure_ascii=False
                )
                row["logit_novel_terms"] = json.dumps(
                    novel_terms(row["logit_top_tokens"], case), ensure_ascii=False
                )
            rows.extend(case_rows)
            if index % 25 == 0:
                print(f"[j-lens-datasets] {index}/{len(selected)} cases", flush=True)
    finally:
        del model
        clear_device_cache()
    if not rows:
        raise RuntimeError("no readouts produced")
    summaries, deltas = summarize(rows)
    _write_csv(run_dir / "readouts.csv", rows)
    _write_csv(run_dir / "same_answer_pair_deltas.csv", deltas)
    _write_json(run_dir / "errors.json", errors)
    _write_json(run_dir / "summary.json", {
        "model_id": model_ids[0], "lens_source": str(lens_cfg["artifact_path"]),
        "lens_fit_prompts": lens.n_prompts, "source_layers": list(source_layers),
        "positions_from_answer_marker": list(positions),
        "prompt_format": prompt_format,
        "n_selected_cases": len(selected),
        "n_readout_cases": len({row["case_id"] for row in rows}),
        "n_errors": len(errors),
        "n_same_answer_pairs": len({(row["dataset"], row["pair_id"]) for row in deltas}),
        "elapsed_seconds": round(time.time() - started, 1),
        "groups": summaries,
        "limits": [
            "Descriptive J-Lens readout, not a causal intervention or free-generation outcome.",
            "The top-token novelty filter is lexical only; it does not validate "
            "intermediate concepts.",
            "The lens was fitted on Hagendorff CRT matched controls, not a broad generic corpus.",
            "Only two source layers were fitted; this is not an all-layer trajectory.",
        ],
    })
    print(f"ARTIFACT_DIR={run_dir}", flush=True)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-root", default=Path("outputs/experiments"), type=Path)
    args = parser.parse_args()
    run(args.config, args.output_root)


if __name__ == "__main__":
    main()
