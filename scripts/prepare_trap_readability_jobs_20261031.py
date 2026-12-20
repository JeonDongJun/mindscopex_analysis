"""Prepare four-model, identical-data OFF64/ON512 behavior-pilot configurations."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

JOB = "trap_readability_behavior_20261031"
SYSTEM = (
    "Give the final answer as exactly one number. Do not include units, words, labels, "
    "or explanation in the final answer."
)
SUFFIX = " Give one number only.\nAnswer:"
FROZEN_SOURCES = {
    "experiments/jobs/targeted_multimodel_behavior_v2.py": (
        "d241af1538a1ee69db075b2ad19d6fa8556a3093beaa068e2c1d57178ca3704c"
    ),
    "experiments/jobs/greedy_counterfactual_behavior.py": (
        "98c25106d45a01a86e78f0395b0fb20b204ee7b775852ee8782af057700d72eb"
    ),
}
ASSET_ROOT = "experiments/assets/jlens_followup_20261010/trap_readability_pilot_20261031"
BUILDER = "scripts/prepare_trap_readability_pilot_20261031.py"
MANIFEST = "experiments/assets/targeted_qwen35_model_manifest_20261007.json"
OUTPUT = ROOT / "results/analysis/trap_readability_pilot_20261031"
MODELS = {
    "2b": "Qwen/Qwen3.5-2B",
    "9b": "Qwen/Qwen3.5-9B",
    "27b": "Qwen/Qwen3.5-27B",
    "35ba3b": "Qwen/Qwen3.5-35B-A3B",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def toml_value(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return "[" + ", ".join(map(toml_value, value)) + "]"
    if isinstance(value, dict):
        return (
            "{ " + ", ".join(toml_value(k) + " = " + toml_value(v) for k, v in value.items()) + " }"
        )
    return str(value)


def render(config):
    return (
        "\n\n".join(
            "["
            + section
            + "]\n"
            + "\n".join(key + " = " + toml_value(value) for key, value in table.items())
            for section, table in config.items()
        )
        + "\n"
    )


def asset_path(index):
    if type(index) is not int or not 0 <= index <= 255:
        raise ValueError("Pilot_batch_index_0_through_255_required")
    return f"{ASSET_ROOT}/b{index:03d}/cohort.json"


def build_config(size, chunk, index=0, *, root=ROOT):
    root = Path(root)
    from scripts.prepare_trap_readability_pilot_20261031 import validate_asset

    asset_relative = asset_path(index)
    asset = json.loads((root / asset_relative).read_bytes())
    validate_asset(asset)
    manifest = json.loads((root / MANIFEST).read_bytes())["models"][MODELS[size]]
    if type(chunk) is not int or not 1 <= chunk <= (len(asset["cases"]) + 31) // 32:
        raise ValueError("One_based_pilot_chunk_required")
    cases = asset["cases"][(chunk - 1) * 32 : chunk * 32]
    worker_path = "experiments/jobs/" + JOB + ".py"
    config = {
        "run": {
            "name": f"research_20261031_trap_readability_b{index:02d}_c{chunk:02d}_{size}",
            "job": JOB,
        },
        "model": {
            "id": MODELS[size],
            "revision": manifest["revision"],
            "dtype": "bfloat16",
            "device_map": "auto",
            "attn_implementation": "sdpa",
        },
        "generation": {
            "do_sample": False,
            "num_beams": 1,
            "seeds": [42],
            "thinking_modes": [False, True],
            "system_prompt": SYSTEM,
            "non_thinking_max_new_tokens": 64,
            "thinking_max_new_tokens": 512,
            "max_retries": 0,
            "use_cache": True,
        },
        "probe": {
            "cohort_path": asset_relative,
            "chunk": chunk,
            "batch_index": index,
            "global_case_count": len(asset["cases"]),
            "chunk_case_count": len(cases),
            "runtime_suffix": SUFFIX,
            "capture_residual_layers": [47, 55, 63] if size == "27b" else [],
        },
        "provenance": {
            "cohort_path": asset_relative,
            "cohort_sha256": sha(root / asset_relative),
            "model_manifest_path": MANIFEST,
            "model_manifest_sha256": sha(root / MANIFEST),
            "model_revision": manifest["revision"],
            "model_config_sha256": manifest["config_sha256"],
            "job_source_path": worker_path,
            "job_source_sha256": sha(root / worker_path),
            "builder_source_path": BUILDER,
            "builder_source_sha256": sha(root / BUILDER),
            "indirect_worker_sources": FROZEN_SOURCES,
            "feature_selection_allowed": False,
            "independent_final_test": False,
            "behavior_pilot_only": True,
        },
        "colab": {"gpu": "T4" if size == "2b" else "G4"},
        "remote": {
            "source": "archive",
            "repo_dir": "/content/mindscopex_analysis",
            "output_root": "/content/mindscopex_artifacts",
        },
    }
    return config


def make_batch(index=0, *, root=ROOT):
    root = Path(root)
    from scripts.prepare_trap_readability_pilot_20261031 import write_asset

    write_asset(root=root, index=index)
    asset_relative = asset_path(index)
    asset = json.loads((root / asset_relative).read_bytes())
    chunks = (len(asset["cases"]) + 31) // 32
    configs, jobs = [], []
    for chunk in range(1, chunks + 1):
        for size in MODELS:
            config = build_config(size, chunk, index, root=root)
            path = root / "experiments/configs" / (config["run"]["name"] + ".toml")
            text = render(config)
            if path.exists() and path.read_text(encoding="utf-8") != text:
                raise ValueError("Existing_pilot_configuration_must_not_be_overwritten")
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                path.write_text(text, encoding="utf-8")
            configs.append(path.relative_to(root).as_posix())
            jobs.append(
                {
                    "id": config["run"]["name"],
                    "config": path.relative_to(root).as_posix(),
                    "model_id": MODELS[size],
                    "model_size": size,
                    "chunk": chunk,
                    "batch_index": index,
                    "dataset_sha256": sha(root / asset_relative),
                    "depends_on": [],
                    "timeout_seconds": 5400,
                    "min_remaining_seconds": 900,
                    "max_attempts": 1,
                    "max_collection_attempts": 3,
                    "collection_timeout_seconds": 600,
                    "analysis": [
                        {
                            "argv": [
                                "/home/jdj98/.local/share/uv/tools/google-colab-cli/bin/python",
                                "scripts/report_trap_readability_pilot_20261031.py",
                                "--audit-run",
                                "{run_dir}",
                                "--save",
                                "--output-root",
                                (OUTPUT.relative_to(ROOT) / f"b{index:02d}").as_posix(),
                            ],
                            "timeout_seconds": 600,
                        }
                    ],
                }
            )
    output = root / OUTPUT.relative_to(ROOT) / f"b{index:02d}"
    output.mkdir(parents=True, exist_ok=True)
    batch = {
        "index": index,
        "job": JOB,
        "cohort_path": asset_relative,
        "cohort_sha256": sha(root / asset_relative),
        "cases": len(asset["cases"]),
        "chunks": chunks,
        "configs": configs,
        "jobs": jobs,
        "GPU_execution_started": False,
    }
    (output / "prepared_jobs.json").write_text(json.dumps(batch, indent=2), encoding="utf-8")
    return batch


def prepare(*, root=ROOT):
    return make_batch(0, root=root)["configs"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(make_batch(args.index)))


if __name__ == "__main__":
    main()
