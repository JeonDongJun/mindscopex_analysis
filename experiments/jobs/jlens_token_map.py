"""Paper-style token-position J-Lens map for a few prespecified lure examples.

The saved lens has only two source layers; this maps positions, not a complete
layer trajectory. A synthetic arithmetic item checks whether an unspoken,
single-token intermediate can be recovered at all.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from experiments.jobs.jacobian_lens_crt import _decode_token  # noqa: E402
from experiments.runners.config import load_toml, run_name, table  # noqa: E402
from mindscopex_analysis.lure_datasets import load_lure_dataset  # noqa: E402
from mindscopex_analysis.models import (  # noqa: E402
    clear_device_cache,
    load_qwen_text_generation_model,
    recommended_dtype_name,
    use_fp32_output_head,
)


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _selected_items(raw: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for spec in raw:
        if "prompt" in spec:
            item = {"id": str(spec["id"]), "dataset": "positive_control",
                    "prompt": str(spec["prompt"]),
                    "intermediate": str(spec.get("intermediate", ""))}
        else:
            dataset = str(spec["dataset"])
            case_id = str(spec["case_id"])
            matches = [case for case in load_lure_dataset(dataset) if case.case_id == case_id]
            if len(matches) != 1:
                raise ValueError(f"expected exactly one {dataset}/{case_id}")
            item = {"id": case_id, "dataset": dataset,
                    "prompt": matches[0].prompt,
                    "intermediate": str(spec.get("intermediate", ""))}
        items.append(item)
    return items


def _single_token_ids(tokenizer: Any, text: str) -> list[int]:
    if not text:
        return []
    candidates: list[int] = []
    for variant in (text, " " + text):
        ids = tokenizer.encode(variant, add_special_tokens=False)
        if len(ids) == 1 and int(ids[0]) not in candidates:
            candidates.append(int(ids[0]))
    return candidates


def run(config_path: Path, output_root: Path) -> Path:
    import jlens

    config = load_toml(config_path)
    run_dir = output_root / run_name(config)
    run_dir.mkdir(parents=True, exist_ok=True)
    lens_cfg = table(config, "lens")
    items = _selected_items(config["items"])
    source_layers = tuple(int(layer) for layer in lens_cfg["source_layers"])
    top_k = int(lens_cfg.get("top_k", 10))
    lens = jlens.JacobianLens.load(str(lens_cfg["artifact_path"]))
    if lens.n_prompts != int(lens_cfg["fit_prompts"]) or lens.source_layers != list(source_layers):
        raise ValueError("frozen J-Lens metadata does not match config")
    model_ids = table(config, "model")["ids"]
    if not isinstance(model_ids, list) or len(model_ids) != 1:
        raise ValueError("[model].ids must contain exactly one model")
    dtype = str(table(config, "model").get("dtype", "auto"))
    dtype = recommended_dtype_name() if dtype == "auto" else dtype
    model, processor = load_qwen_text_generation_model(
        str(model_ids[0]), dtype=dtype, device_map="auto"
    )
    started = time.time()
    rows: list[dict[str, Any]] = []
    try:
        tokenizer = getattr(processor, "tokenizer", processor)
        lens_model = jlens.from_hf(model, tokenizer, force_bos=False)
        if lens_model.d_model != lens.d_model:
            raise ValueError("frozen lens is incompatible with model")
        use_fp32_output_head(model)
        for item in items:
            input_ids = tokenizer(item["prompt"], return_tensors="pt")["input_ids"].to(
                lens_model.input_device
            )
            pinned_ids = _single_token_ids(tokenizer, item["intermediate"])
            with torch.no_grad(), jlens.ActivationRecorder(
                lens_model.layers, at=list(source_layers)
            ) as recorder:
                lens_model.forward(input_ids)
                activations = {
                    layer: recorder.activations[layer].detach() for layer in source_layers
                }
            for layer in source_layers:
                jacobian = lens.jacobians[layer].to(
                    device=activations[layer].device, dtype=torch.float32
                )
                residuals = activations[layer][0].float()
                j_logits = lens_model.unembed(residuals @ jacobian.T).float()
                plain_logits = lens_model.unembed(residuals).float()
                j_top = j_logits.topk(top_k, dim=-1).indices.detach().cpu().tolist()
                plain_top = plain_logits.topk(top_k, dim=-1).indices.detach().cpu().tolist()
                for position in range(input_ids.shape[-1]):
                    ranks = [
                        int((j_logits[position] > j_logits[position, token_id]).sum().item()) + 1
                        for token_id in pinned_ids
                    ]
                    plain_ranks = [
                        int(
                            (
                                plain_logits[position]
                                > plain_logits[position, token_id]
                            ).sum().item()
                        )
                        + 1
                        for token_id in pinned_ids
                    ]
                    rows.append({
                        "id": item["id"], "dataset": item["dataset"],
                        "layer": layer, "position": position,
                        "is_final_position": position == input_ids.shape[-1] - 1,
                        "source_token": _decode_token(
                            tokenizer, int(input_ids[0, position].item())
                        ),
                        "j_top_tokens": json.dumps([
                            _decode_token(tokenizer, token_id) for token_id in j_top[position]
                        ], ensure_ascii=False),
                        "plain_top_tokens": json.dumps([
                            _decode_token(tokenizer, token_id) for token_id in plain_top[position]
                        ], ensure_ascii=False),
                        "intermediate": item["intermediate"],
                        "intermediate_rank": min(ranks) if ranks else "",
                        "plain_intermediate_rank": (
                            min(plain_ranks) if plain_ranks else ""
                        ),
                    })
                del j_logits, plain_logits, jacobian
            print(f"[j-lens-token-map] {item['id']} complete", flush=True)
    finally:
        del model
        clear_device_cache()
    with (run_dir / "token_readouts.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _write_json(run_dir / "summary.json", {
        "model_id": model_ids[0], "prompt_format": "plain",
        "lens_fit_prompts": lens.n_prompts, "source_layers": list(source_layers),
        "items": items, "n_rows": len(rows),
        "elapsed_seconds": round(time.time() - started, 1),
        "limit": "Two-layer, position-level descriptive map; not a causal effect "
        "or full trajectory.",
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
