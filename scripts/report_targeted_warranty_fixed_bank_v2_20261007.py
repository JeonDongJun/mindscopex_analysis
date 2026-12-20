"""Fresh V2 import-transport scientific exports; preserve original failed V1 records."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import FunctionType

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts import prepare_targeted_warranty_fixed_bank_causal_v2_20261007 as frozen  # noqa: E402
from scripts import report_targeted_warranty_fixed_bank_20261007 as original  # noqa: E402

DRIVER_SHA = "ef60ada56334fec7fdfd5dff862affb8e8f5cecdde4adf4dd596ec911a159e72"
HELPER_SHA = "558d32fe2e0258ed935d20add065595fd518aaafd90bd082948daa4d4f33d0cf"
ORIGINAL_REPORTER_SHA = "ce1126ce586f5a9e578b43e881681c994822f1a22040f192c6a7f60a2b5d4ed9"
DEFAULT = original.DEFAULT
TRANSPORT_NOTE = (
    "최초 V1은 실행 파일을 불러오는 연결 오류로 종료됐습니다. 원 실패 기록은 보존하며 "
    "완료된 과학적 결과나 개입 실패 사례로 세지 않습니다. V2는 같은 12문항·72조건을 "
    "유지하고, 새 파일을 처음 불러오는 연결만 수정한 별도 실행입니다."
)


def namespace():
    if original.sha(Path(original.__file__).read_bytes()) != ORIGINAL_REPORTER_SHA:
        raise ValueError("Frozen_V1_presentation_reader_changed")
    ns = {
        **vars(original),
        "ROOT": ROOT,
        "__file__": __file__,
        "frozen": frozen,
        "DRIVER_SHA": DRIVER_SHA,
        "HELPER_SHA": HELPER_SHA,
    }
    for key, function in vars(original).items():
        if isinstance(function, FunctionType) and function.__module__ == original.__name__:
            clone = FunctionType(
                function.__code__,
                ns,
                function.__name__,
                function.__defaults__,
                function.__closure__,
            )
            clone.__kwdefaults__ = dict(function.__kwdefaults__ or {})
            ns[key] = clone
    return ns


_BOUND = namespace()
read_run = _BOUND["read_run"]


def collect(plan, state, *, root=ROOT, reader=read_run, checkpoint=None):
    result = _BOUND["collect"](plan, state, root=root, reader=reader, checkpoint=checkpoint)
    old_prefix = original.frozen.science.PREFIX
    result.update(
        transport_protocol="cold_import_name_and_fromlist_v2",
        transport_note=TRANSPORT_NOTE,
        original_scientific_protocol_changed=False,
        original_V1_workflow_records=[
            {
                "job_id": job["id"],
                "status": state.get("jobs", {}).get(job["id"], {}).get("status"),
                "run_directory": state.get("jobs", {}).get(job["id"], {}).get("run_dir"),
                "error": state.get("jobs", {}).get(job["id"], {}).get("error"),
                "counted_as_completed_scientific_result": False,
            }
            for job in plan["jobs"]
            if job["id"].startswith(old_prefix) and not job["id"].startswith(frozen.science.PREFIX)
        ],
    )
    return result


def outputs(result):
    files = _BOUND["outputs"](result)
    files["README.md"] += ("\n\n" + TRANSPORT_NOTE + "\n").encode()
    files["report.html"] = files["report.html"].replace(
        b"</html>", ("<p>" + original.esc(TRANSPORT_NOTE) + "</p></html>").encode()
    )
    manifest = json.loads(files["report_manifest.json"])
    manifest.update(
        original_reader_sha256=ORIGINAL_REPORTER_SHA,
        original_V1_failures_not_scientific_negatives=True,
        files={n: original.sha(raw) for n, raw in files.items() if n != "report_manifest.json"},
    )
    files["report_manifest.json"] = frozen.encoded(manifest)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    _BOUND["verify_support"]()
    result = collect(
        json.loads(args.queue.read_bytes()),
        json.loads(args.state.read_bytes()),
        checkpoint=args.checkpoint,
    )
    if args.save and result["actual_verified_inputs"]:
        DEFAULT.mkdir(parents=True, exist_ok=True)
        for name, raw in outputs(result).items():
            (DEFAULT / name).write_bytes(raw)
    print(
        json.dumps(
            {
                "actual_verified_inputs": result["actual_verified_inputs"],
                "counts": result["counts"],
                "saved": bool(args.save and result["actual_verified_inputs"]),
                "output": str(DEFAULT),
                "source_statuses": result["source_statuses"],
                "model_generation_calls": 0,
                "queue_writes": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
