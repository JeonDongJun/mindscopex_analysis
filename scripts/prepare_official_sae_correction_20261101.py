"""Prepare separate corrected configs; no queue changes, allocation or launch.

All four sizes reuse the exact c00 cohort. The historical 35B fixed dense policy
is NOT silently relabelled: its template is converted to fresh discovery. Old
configs, assets, policies, supervisors and source hashes remain unchanged.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from experiments.jobs import lure_mechanism_factorial_v4_20261101 as worker  # noqa: E402
from experiments.runners.config import load_toml  # noqa: E402

SIZES = ("2b", "9b", "27b", "35ba3b")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def corrected_config(config, *, name, template_path):
    if config["run"].get("job") != "lure_mechanism_factorial_v3_20261031":
        raise ValueError("Only_explicit_historical_v3_templates_are_supported")
    if not re.fullmatch(r"research_20261101_official_[A-Za-z0-9_-]+", name):
        raise ValueError("Separate_safe_corrected_run_name_required")
    result = copy.deepcopy(config)
    result["run"] = {"name": name, "job": worker.JOB}
    result["probe"]["phase"] = "mechanism_discovery"
    result["probe"]["sae_encoding_id"] = worker.ENCODING_ID
    result["probe"].pop("fixed_policy_path", None)
    result["probe"].pop("fixed_policy_sha256", None)
    provenance = result["provenance"]
    provenance["job_source_sha256"] = sha(Path(worker.__file__))
    provenance["source_template_path"] = Path(template_path).relative_to(ROOT).as_posix()
    provenance["source_template_sha256"] = sha(template_path)
    for relative in (
        worker.OFFICIAL_HELPER,
        worker.FROZEN_V3.relative_to(ROOT).as_posix(),
    ):
        provenance["worker_contract_sources"][relative] = sha(ROOT / relative)
    provenance["encoder_correction_is_new_experiment_not_old_result_relabelling"] = True
    # A T4 can fit 2B, while the larger native BF16 models retain G4 requests.
    result["colab"]["gpu"] = "T4" if result["model"]["id"].endswith("-2B") else "G4"
    worker.validate_encoder_contract(result)
    return result


def toml_value(value):
    if isinstance(value, dict):
        return "{ " + ", ".join(
            json.dumps(k) + " = " + toml_value(v) for k, v in value.items()
        ) + " }"
    if isinstance(value, list):
        return "[" + ", ".join(toml_value(v) for v in value) + "]"
    return json.dumps(value, ensure_ascii=False)


def toml_text(config):
    return "\n".join(
        f"[{section}]\n" + "\n".join(
            f"{key} = {toml_value(value)}" for key, value in values.items()
        ) for section, values in config.items()
    ) + "\n"


def prepare(destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    records = []
    for size in SIZES:
        phase = "confirmation" if size == "35ba3b" else "discovery"
        template = ROOT / (
            "experiments/configs/research_20261031_factorial_c00_"
            f"mechanism_{phase}_{size}.toml"
        )
        name = f"research_20261101_official_c00_mechanism_discovery_{size}"
        config = corrected_config(load_toml(template), name=name, template_path=template)
        path = destination / f"{name}.toml"
        content = toml_text(config)
        if path.exists():
            if path.read_text(encoding="utf-8") != content:
                raise ValueError("Never_replace_an_existing_corrected_config")
        else:
            with path.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(content)
        records.append({
            "config": str(path), "model": config["model"]["id"],
            "cohort_sha256": config["probe"]["dataset_sha256"],
            "sae_encoding_id": worker.ENCODING_ID,
            "remote_launched": False, "GPU_model_loaded": False,
        })
    if len({r["cohort_sha256"] for r in records}) != 1:
        raise ValueError("All_four_models_must_use_the_same_cohort")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path,
        default=ROOT / "experiments/configs/official_sae_correction_20261101",
    )
    args = parser.parse_args()
    print(json.dumps(prepare(args.output_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
