"""Replay exact independent OFF transcripts; capture all blocks, never final RMSNorm."""

from __future__ import annotations

import hashlib
import time


def bytes_sha(value):
    return hashlib.sha256(value).hexdigest()


def capture(model, rows, cases, output, plan, parent):
    import numpy as np
    import torch

    by_id = {case["case_id"]: case for case in cases}
    key = rows[0]["model_key"]
    hidden_size = model.config.text_config.hidden_size
    blocks = model.model.language_model.layers
    expected = plan["models"][key]["num_hidden_layers"]
    if len(blocks) != expected:
        raise ValueError("Post-decoder block path or layer count differs")
    panel_ids = set(plan["token_panel_case_ids"])
    metadata = []
    panel_cursor = 0
    for index, row in enumerate(rows):
        case = by_id[row["case_id"]]
        prompt = row["prompt"]
        prompt_ids = prompt["input_ids"]
        ids = prompt_ids + row["generated_ids"]
        user_start = prompt["text"].find(case["question"])
        if user_start < 0:
            raise ValueError("Actual user question missing in native prompt")
        user_end = user_start + len(case["question"])
        query_start = prompt["text"].find(case["query"], user_start)
        if query_start < 0:
            raise ValueError("Actual query span missing")
        user_positions = [
            i
            for i, (a, b) in enumerate(prompt["offsets"])
            if b > user_start and a < user_end and b > a
        ]
        if not user_positions:
            raise ValueError("No user text tokens")
        last_generated = len(ids) - 1
        if row["generated_ids"] and ids[-1] in row["generation_stop_ids"]:
            last_generated -= 1
        anchors = [len(prompt_ids) - 1, max(user_positions), last_generated]
        if any(i < 0 or i >= len(ids) for i in anchors):
            raise ValueError("Anchor outside the consumed transcript")
        panel = case["case_id"] in panel_ids
        record = {
            "index": index,
            "case_id": case["case_id"],
            "scenario_id": case["scenario_id"],
            "family": case["family"],
            "condition": case["condition"],
            "analysis_split": case["analysis_design"]["analysis_split"],
            "template_group_id": case["template_group_id"],
            "anchor_positions": anchors,
            "prompt_length": len(prompt_ids),
            "transcript_length": len(ids),
            "all_ids_sha256": parent.value_sha(ids),
            "user_char_span": [user_start, user_end],
            "query_char_span": [query_start, query_start + len(case["query"])],
            "token_panel": panel,
            "panel_offset": panel_cursor if panel else None,
            "panel_length": len(ids) if panel else 0,
            "behavior_outcome_not_used_for_selection": row["outcome"],
        }
        if panel:
            panel_cursor += len(ids)
        metadata.append(record)
    if sum(m["token_panel"] for m in metadata) != 96:
        raise ValueError("Exactly the predeclared96 token-localization inputs required")
    directory = output / "states"
    cache = output / "capture_cache"
    directory.mkdir()
    cache.mkdir()
    anchor_maps = [
        np.memmap(
            cache / f"a{layer}.u16", dtype="uint16", mode="w+", shape=(len(rows), 3, hidden_size)
        )
        for layer in range(len(blocks))
    ]
    panel_maps = [
        np.memmap(
            cache / f"p{layer}.u16", dtype="uint16", mode="w+", shape=(panel_cursor, hidden_size)
        )
        for layer in range(len(blocks))
    ]
    active = {"record": None, "ids": None, "visited": set()}

    def hook_for(layer):
        def collect(_module, _inputs, result):
            record = active["record"]
            if layer in active["visited"]:
                raise ValueError("Block fired twice in one teacher-forced forward")
            hidden = result[0] if isinstance(result, tuple) else result
            if hidden.shape != (1, record["transcript_length"], hidden_size):
                raise ValueError("Block residual dimensions differ")
            selected = hidden[0, record["anchor_positions"]].detach().contiguous()
            if selected.dtype != torch.bfloat16 or not bool(torch.isfinite(selected).all()):
                raise ValueError("Finite native BF16 residuals required")
            anchor_maps[layer][record["index"]] = selected.view(torch.uint16).cpu().numpy()
            if record["token_panel"]:
                full = hidden[0].detach().contiguous()
                if not bool(torch.isfinite(full).all()):
                    raise ValueError("Nonfinite token panel residual")
                start = record["panel_offset"]
                panel_maps[layer][start : start + record["panel_length"]] = (
                    full.view(torch.uint16).cpu().numpy()
                )
            active["visited"].add(layer)

        return collect

    handles = [block.register_forward_hook(hook_for(layer)) for layer, block in enumerate(blocks)]
    try:
        for row, record in zip(rows, metadata, strict=True):
            ids = row["prompt"]["input_ids"] + row["generated_ids"]
            active.update(record=record, ids=ids, visited=set())
            tensor = torch.tensor([ids], device="cuda:0")
            with torch.inference_mode():
                result = model(
                    input_ids=tensor,
                    attention_mask=torch.ones_like(tensor),
                    use_cache=False,
                    logits_to_keep=1,
                )
            if len(active["visited"]) != expected:
                raise ValueError("Missing decoder block capture")
            del result, tensor
            if (record["index"] + 1) % 24 == 0:
                parent.atomic_json(
                    output.parent.parent / "driver_status.json",
                    {
                        "status": "capturing",
                        "model_key": key,
                        "n_cases": record["index"] + 1,
                        "expected_cases": len(rows),
                        "all_layers_per_case": expected,
                        "updated_unix": time.time(),
                    },
                )
    finally:
        for handle in handles:
            handle.remove()
    receipts = []
    for layer, (anchors, panel) in enumerate(zip(anchor_maps, panel_maps, strict=True)):
        anchors.flush()
        panel.flush()
        target = directory / f"layer{layer:02d}.npz"
        np.savez_compressed(target, anchors=anchors, panel=panel)
        receipts.append(
            {
                "layer": layer,
                "path": target.relative_to(output).as_posix(),
                "sha256": parent.file_sha(target),
                "bytes": target.stat().st_size,
                "anchor_shape": list(anchors.shape),
                "panel_shape": list(panel.shape),
                "anchors_u16_sha256": bytes_sha(anchors.tobytes()),
                "panel_u16_sha256": bytes_sha(panel.tobytes()),
                "storage_dtype": "uint16 view of BF16; never numeric integer conversion",
            }
        )
        parent.atomic_json(
            output.parent.parent / "driver_status.json",
            {
                "status": "packing_states",
                "model_key": key,
                "layer": layer,
                "expected_layers": expected,
                "updated_unix": time.time(),
            },
        )
    parent.atomic_json(
        output / "capture_metadata.json",
        {
            "model_key": key,
            "n_cases": len(rows),
            "n_panel_cases": 96,
            "n_panel_tokens": panel_cursor,
            "anchor_names": ["prompt_end", "user_end", "last_generated_non_eos"],
            "primary_feature_analysis_anchor": "prompt_end",
            "hook_point": "post-decoder-block, before final global RMSNorm",
            "state_timing": "After reading token t; predicts token t+1; exact transcript replay.",
            "teacher_forced_not_incremental_kernel_bitwise_claim": True,
            "cases": metadata,
            "layers": receipts,
        },
    )
    parent.atomic_json(
        output / "states_completion.json",
        {
            "status": "complete",
            "n_cases": len(rows),
            "n_layers": expected,
            "n_panel_cases": 96,
            "capture_metadata_sha256": parent.file_sha(output / "capture_metadata.json"),
            "model_receipt_sha256": parent.file_sha(output / "model_receipt.json"),
            "behavior_sha256": parent.file_sha(output / "behavior.jsonl"),
        },
    )
