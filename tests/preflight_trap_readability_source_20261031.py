"""Four-model OFF64/ON512 source ZIP preflight, never a remote/GPU receipt."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
import zipfile
from pathlib import Path

from experiments.jobs import trap_readability_behavior_20261031 as worker
from experiments.runners.collect_artifacts import make_source_archive
from scripts import prepare_trap_readability_jobs_20261031 as prepare
from scripts import report_trap_readability_pilot_20261031 as report


def main():
    batch = prepare.make_batch(0)
    output = Path(tempfile.mkdtemp(prefix="readability1031_preflight_"))
    records = []
    for relative in batch["configs"][:4]:
        path = prepare.ROOT / relative
        config = tomllib.loads(path.read_text(encoding="utf-8"))
        run = output / path.stem
        run.mkdir()
        shutil.copyfile(path, run / "config.toml")
        assets = [config["probe"]["cohort_path"], config["provenance"]["model_manifest_path"]]
        archive = make_source_archive(
            prepare.ROOT,
            run / "source.zip",
            scoped_asset_directory="experiments/assets",
            required_scoped_assets=assets,
            asset_scope_job=prepare.JOB,
        )
        (run / "source_upload_receipt.json").write_text(
            json.dumps(
                {
                    "status": "verified_complete_source_upload",
                    "source_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                    "source_size_bytes": archive.stat().st_size,
                    "LOCAL_TEST_FIXTURE_NOT_REMOTE_UPLOAD": True,
                    "remote_uploaded": False,
                }
            ),
            encoding="utf-8",
        )
        cases, model, index, chunk = report.verify_source(run, config)
        asset = json.loads((prepare.ROOT / config["probe"]["cohort_path"]).read_bytes())
        assert len(worker.config_contract(config, asset)) == 32
        extracted = Path(tempfile.mkdtemp(prefix="r31_"))
        with zipfile.ZipFile(archive) as zipped:
            assert zipped.testzip() is None
            assert set(
                n for n in zipped.namelist() if Path(n).is_relative_to("experiments/assets")
            ) == set(assets)
            assert all(
                not Path(n).is_absolute() and ".." not in Path(n).parts for n in zipped.namelist()
            )
            zipped.extractall(extracted)
        code = (
            "import json;from pathlib import Path;"
            "from experiments.jobs import trap_readability_behavior_20261031 as w;"
            "c=w.private.load_toml(Path(" + repr(str(extracted / relative)) + "));"
            "a=json.loads((w.ROOT/c['probe']['cohort_path']).read_bytes());"
            "cases=w.config_contract(c,a);assert len(cases)==32;"
            "assert w.private.native.policy(True)['max_new_tokens']==512;"
            "assert w.private.native.policy(False)['max_new_tokens']==64;"
            "print(json.dumps(dict(cases=len(cases),source_root=str(w.ROOT),model_loaded=False)))"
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
        checked = json.loads(process.stdout)
        assert Path(checked["source_root"]).resolve() == extracted.resolve()
        record = {
            "model_id": model["id"],
            "batch_index": index,
            "chunk": chunk,
            "cases": len(cases),
            "source_bytes": archive.stat().st_size,
            "source_CRC_SHA_config_verified": True,
            "extracted_source_contract_and_actual_policy_verified": True,
            "OFF_budget": 64,
            "ON_budget": 512,
            "model_loaded": False,
            "remote_uploaded": False,
            "worker_sha256": config["provenance"]["job_source_sha256"],
        }
        records.append(record)
        print(json.dumps(record), flush=True)
    summary = {"kind": "local_preflight_not_GPU_evidence", "records": records}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        json.dumps({"records": len(records), "summary": str(output / "summary.json")}), flush=True
    )


if __name__ == "__main__":
    main()
