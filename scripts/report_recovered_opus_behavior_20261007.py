"""Publish the Opus cohort from separate, recomputed family-projection audits.

Never changes original workflow state, run artifacts, or their failed analysis
history. A private reporter reads explicit recovery receipts instead of absent
original analysis.json files, and accepts only the proven family shadowing.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts import recover_opus_behavior_family_audit_20261007 as recovery  # noqa: E402

REPORTER_PATH = "scripts/summarize_opus_behavior_20261007.py"
REPORTER_SHA = "09565abdab5ae9d7748618b4ded586a23ceb66387f0ab4fe888c4af4557e703b"
OUTPUT = "results/analysis/opus_type_behavior_20261007"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def project_reader_function(source):
    """Change one metadata-comparison value, not any other reporting checks."""
    tree = ast.parse(source)
    functions = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "read_run"
    ]
    if len(functions) != 1:
        raise ValueError("Exactly_one_original_reader_required")

    class Project(ast.NodeTransformer):
        changed = 0

        def visit_Call(self, node):
            self.generic_visit(node)
            if (
                isinstance(node.func, ast.Name)
                and node.func.id == "same"
                and len(node.args) == 2
                and not node.keywords
                and ast.unparse(node.args[0]) == "row.get(field)"
                and isinstance(node.args[1], ast.Name)
                and node.args[1].id == "value"
            ):
                node.args[1] = ast.IfExp(
                    test=ast.Compare(
                        left=ast.Name(id="field", ctx=ast.Load()),
                        ops=[ast.Eq()],
                        comparators=[ast.Constant("family")],
                    ),
                    body=ast.parse("by_id[key[0]]['primary_type']", mode="eval").body,
                    orelse=ast.Name(id="value", ctx=ast.Load()),
                )
                self.changed += 1
            return node

    transform = Project()
    function = transform.visit(functions[0])
    if transform.changed != 1:
        raise ValueError("Exactly_one_family_metadata_value_projection_required")
    return ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))


def private_reporter(*, root=ROOT):
    root = Path(root)
    path = root / REPORTER_PATH
    source = path.read_bytes()
    if digest(source) != REPORTER_SHA:
        raise ValueError("Pinned_original_reporter_changed")
    spec = importlib.util.spec_from_file_location("_opus_recovered_reporter", path)
    if spec is None or spec.loader is None:
        raise ValueError("Private_reporter_import_failed")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Trusted, pinned local source only; never candidate or model output code.
    exec(compile(project_reader_function(source), str(path), "exec"), module.__dict__)
    return module


def collect(*, root=ROOT):
    root = Path(root).resolve()
    state, state_sha = recovery.frozen_state(root)
    module = private_reporter(root=root)
    native_load, native_sha = module.load, module.file_sha
    receipts, sidecars = {}, {}
    for job_id, job in state["jobs"].items():
        receipt = recovery.load_recovery_receipt(job_id, root=root)
        run = recovery.resolve_run(job, root).resolve()
        if (run / "analysis.json").exists():
            raise ValueError("Never_shadow_an_existing_original_analysis")
        receipts[run] = receipt
        sidecars[run] = root / recovery.OUTPUT_PATH / (run.name + ".json")

    def load_with_explicit_recovery(path):
        path = Path(path).resolve()
        if path.name == "analysis.json" and path.parent in receipts:
            return receipts[path.parent]["native_audit_result"]
        return native_load(path)

    def sha_with_explicit_recovery(path):
        path = Path(path).resolve()
        if path.name == "analysis.json" and path.parent in sidecars:
            return native_sha(sidecars[path.parent])
        return native_sha(path)

    module.load, module.file_sha = load_with_explicit_recovery, sha_with_explicit_recovery
    module.LIMITS = [line for line in module.LIMITS if "텐서 감사를 새로 실행하지" not in line]
    module.LIMITS.append(
        "원 실행 상태의 분석 실패 8건은 그대로 유지합니다. 문제군 ID와 유형명이 family 칸에서 "
        "충돌한 것만 별도 감사에 반영해 토큰·점수·activation·전체 SHA를 다시 검증했습니다. "
        "모델 재추론은 0회이며, 복구 감사 기록은 원본 analysis.json과 별도 파일입니다."
    )
    asset = json.loads((root / recovery.DATASET_PATH).read_bytes())
    verified, operational = [], []
    for job_id, job in state["jobs"].items():
        run = recovery.resolve_run(job, root).resolve()
        result = module.read_run(
            run, recovery.DATASET_PATH, asset, recovery.DATASET_SHA256, root=root
        )
        result["evidence"].update(
            recovery_receipt_path=sidecars[run].relative_to(root).as_posix(),
            analysis_source="separate_family_projection_recovery_receipt",
            original_job_status="failed",
            original_job_error="analysis returned 1",
            scientific_tensor_audit="recomputed_native_CPU_under_exact_family_projection",
        )
        verified.append(result)
        operational.append(
            {
                "job_id": job_id,
                "model_id": receipts[run]["native_audit_result"]["model_id"],
                "status": "failed",
                "original_error": job["error"],
                "separate_scientific_recovery_verified": True,
            }
        )
    result = module.aggregate(asset, recovery.DATASET_SHA256, verified, operational)
    if result["observed_verified_generations"] != 360:
        raise ValueError("All_360_recovered_actual_generations_required")
    if digest((root / recovery.STATE_PATH).read_bytes()) != state_sha:
        raise ValueError("Original_state_changed_during_reporting")
    result.update(
        native_tensor_audit_recomputed=True,
        recovery={
            "original_workflow_failed_jobs": 8,
            "recovered_verified_jobs": 8,
            "new_model_calls": 0,
            "original_state_and_run_artifacts_modified": False,
            "only_metadata_projection": "family: template_id -> primary_type",
        },
    )
    result["source_snapshot"] = {
        "dataset_path": recovery.DATASET_PATH,
        "dataset_sha256": recovery.DATASET_SHA256,
        "original_state_path": recovery.STATE_PATH,
        "original_state_sha256": state_sha,
        "recovery_wrapper_sha256": recovery.source_hashes(root)["wrapper_source_sha256"],
        "original_reporter_sha256": REPORTER_SHA,
        "report_adapter_sha256": digest(Path(__file__).read_bytes()),
    }
    return module, result


def preserve_owned_snapshot(*, root=ROOT):
    """Retain the prior zero-count report; refuse to overwrite user-edited files."""
    root = Path(root)
    output = root / OUTPUT
    manifest = json.loads((output / "snapshot_manifest.json").read_bytes())
    archive = output / "recovery/pre_recovery_report"
    for name, proof in manifest["files"].items():
        if Path(name).name != name or digest((output / name).read_bytes()) != proof["sha256"]:
            raise ValueError("Previous_report_changed_outside_its_owned_snapshot")
    if archive.exists():
        return
    archive.mkdir(parents=True)
    for name in [*manifest["files"], "snapshot_manifest.json"]:
        shutil.copyfile(output / name, archive / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    module, result = collect()
    if args.save:
        preserve_owned_snapshot()
        manifest = module.save(result, ROOT / OUTPUT)
        manifest.update(
            tensor_audit_recomputed=True,
            original_state_and_run_artifacts_modified=False,
            separate_recovery_audits_used=True,
        )
        (ROOT / OUTPUT / "snapshot_manifest.json").write_bytes(module.json_bytes(manifest))
    print(
        json.dumps(
            {
                "status": result["status"],
                "observed_verified_generations": result["observed_verified_generations"],
                "models": [
                    {
                        "model": row["model"],
                        "OFF_correct": row["OFF"]["correct"],
                        "ON_correct": row["ON"]["correct"],
                        "n": row["ON"]["expected_inputs"],
                    }
                    for row in result["models"]
                ],
                "recovery": result["recovery"],
                "saved": args.save,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
