"""Declared27B registry extension plus unchanged native behavior and later replay."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main():
    source = Path(__file__).resolve().parent
    sys.path.insert(0, str(source))
    import native_parent as parent
    import type_capture

    plan = json.loads((source / "phase1_plan.json").read_text())
    for name, expected in plan["source_sha256"].items():
        if parent.file_sha(source / name) != expected:
            raise ValueError("Phase1 frozen source differs")
    parent.MODELS["27b"] = (
        "Qwen/Qwen3.5-27B",
        "fc05daec18b0a78c049392ed2e771dde82bdf654",
        64,
        5120,
    )
    original_loader = parent.load_model
    loaded = {}

    def retain_same_model(config, output):
        result = original_loader(config, output)
        loaded.update(
            model=result[0],
            tokenizer=result[1],
            stop_ids=result[2],
            config=config,
            output=Path(output),
        )
        return result

    parent.load_model = retain_same_model
    # Arguments are passed unchanged to the frozen native main; no generation hooks.
    result = parent.main()
    if result:
        raise RuntimeError("Frozen native behavior failed")
    output = loaded["output"]
    rows = [json.loads(line) for line in (output / "behavior.jsonl").read_text().splitlines()]
    cases, _ = parent.load_inputs(loaded["config"])
    type_capture.capture(loaded["model"], rows, cases, output, plan, parent)


if __name__ == "__main__":
    main()
