"""Offline source/constructor preflight; explicitly NOT a remote upload receipt."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
import zipfile
from pathlib import Path

from experiments.jobs import lure_mechanism_factorial_v3_20261031 as worker
from experiments.runners.collect_artifacts import factorial_required_assets, make_source_archive
from scripts import report_factorial_mechanism_20261031 as report

ROOT = Path(__file__).resolve().parents[1]


def main():
    thin = "--thin" in sys.argv[1:]
    destination = Path(
        tempfile.mkdtemp(
            prefix="factorial1031_thin_preflight_" if thin else "factorial1031_source_preflight_"
        )
    )
    records = []
    for config_path in sorted(
        (ROOT / "experiments/configs").glob("research_20261031_factorial_c00_*.toml")
    ):
        config = tomllib.loads(config_path.read_text(encoding="utf-8-sig"))
        probe = config["probe"]
        run = destination / config_path.stem
        run.mkdir()
        shutil.copyfile(config_path, run / "config.toml")
        scope = "experiments/assets" if thin else "experiments/assets/jlens_followup_20261010"
        assets = [
            probe[key]
            for key in ("dataset_path", "bank_path", "bank_manifest_path", "fixed_policy_path")
            if key in probe
        ]
        if thin:
            assets = factorial_required_assets(config, ROOT)
        started = time.perf_counter()
        source = make_source_archive(
            ROOT,
            run / "source.zip",
            scoped_asset_directory=scope,
            required_scoped_assets=assets,
            **({"asset_scope_job": config["run"]["job"]} if thin else {}),
        )
        packaging_seconds = time.perf_counter() - started
        # The strict byte-verifier is exercised with a clearly labelled offline
        # fixture. These files live only in the OS temp directory, never results.
        fixture = {
            "status": "verified_complete_source_upload",
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "source_size_bytes": source.stat().st_size,
            "LOCAL_TEST_FIXTURE_NOT_REMOTE_UPLOAD": True,
            "remote_uploaded": False,
        }
        (run / "source_upload_receipt.json").write_text(json.dumps(fixture), encoding="utf-8")
        cases, model, bank, parent = report.verify_source(run, config, root=ROOT)
        fixed = report.source_policy(run, config)
        origin = None
        if fixed:
            origin = report.audit_run(fixed["source_provenance"]["source_run_dir"])
            assert origin["verified"] is True
            assert origin["selected_policy"]["candidates"] == fixed["candidates"]
            assert origin["archive_sha256"] == fixed["source_provenance"]["source_archive_sha256"]
            assert (
                origin["artifact_sha256"]["results.json"]
                == fixed["source_provenance"]["results_sha256"]
            )
            assert origin["source_job_sha256"] == fixed["source_provenance"]["job_source_sha256"]
        instance = worker.MechanismSearch(config_path, destination / "constructor_outputs")
        assert instance.model is None and instance.calls() == 0
        assert len(instance.inventory["confirmation_case_ids"]) == 162
        extracted_ctor = None
        if thin:
            # Keep the Windows offline extraction root short; the Colab/Linux
            # archive itself does not have MAX_PATH restrictions.
            extracted = Path(tempfile.mkdtemp(prefix="f31_"))
            with zipfile.ZipFile(source) as zipped:
                actual_assets = {
                    name
                    for name in zipped.namelist()
                    if Path(name).is_relative_to("experiments/assets")
                }
                assert actual_assets == set(assets)
                assert all(
                    not Path(name).is_absolute() and ".." not in Path(name).parts
                    for name in zipped.namelist()
                )
                zipped.extractall(extracted)
            code = (
                "import json; from pathlib import Path; "
                "from experiments.jobs import lure_mechanism_factorial_v3_20261031 as w; "
                "job=w.MechanismSearch(Path("
                + repr(str(extracted / config_path.relative_to(ROOT)))
                + "),Path("
                + repr(str(run / "extracted_constructor_outputs"))
                + ")); "
                "assert job.model is None and job.calls()==0; "
                "assert len(job.cases)==324 and len(job.inventory['confirmation_case_ids'])==162; "
                "entries=[w.science.sae_checkpoint_entry(job.model_id,layer) "
                "for layer in job.sae_layers]; assert len(entries)==3; "
                "print(json.dumps(dict(cases=len(job.cases),model_loaded=False,"
                "SAE_manifest_sites_verified=len(entries),fresh_source_root=str(w.ROOT))))"
            )
            environment = {
                **os.environ,
                "PYTHONPATH": os.pathsep.join([str(extracted), str(extracted / "src")]),
            }
            process = subprocess.run(
                [sys.executable, "-c", code],
                cwd=extracted,
                env=environment,
                text=True,
                capture_output=True,
                timeout=120,
            )
            assert process.returncode == 0, process.stderr
            extracted_ctor = json.loads(process.stdout)
            assert Path(extracted_ctor["fresh_source_root"]).resolve() == extracted.resolve()
        records.append(
            {
                "model": model["id"],
                "cases": len(cases),
                "fresh_baseline": parent is None,
                "worker_sha256": config["provenance"]["job_source_sha256"],
                "source_crc_sha_helper_pins_verified": True,
                "source_bytes": source.stat().st_size,
                "thin_asset_allowlist": thin,
                "packaging_seconds": packaging_seconds,
                "extracted_source_constructor": extracted_ctor,
                "scoped_asset_count": len(assets),
                "fixed_policy": fixed is not None,
                "fixed_policy_origin_FULL_verified": bool(origin and origin["verified"]),
                "model_loaded": False,
                "new_GPU_native_proof": False,
            }
        )
        print(json.dumps(records[-1]), flush=True)
    result = {
        "offline_preflight": True,
        "remote_uploaded": False,
        "destination": str(destination),
        "runs": records,
    }
    (destination / "preflight_summary.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    assert len(records) == 4 and all(r["cases"] == 324 for r in records)
    print(
        json.dumps({"count": 4, "summary": str(destination / "preflight_summary.json")}), flush=True
    )


if __name__ == "__main__":
    main()
