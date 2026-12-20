"""Small route presentation; recorded V3 proof and fresh temporal FULL are distinct."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUTPUT = "results/analysis/presentation/2026-10-07/route_temporal"
SOURCE_RUN = (
    "results/runs/20261007-040805_"
    "research_20261007_targeted_type_bank_generic_causal_budget_v3_L55_ffae82b67706_c01"
)
SOURCE_ANALYSIS_SHA = "56b2ac46bb18a608ec429b1ed0bd4742267f335b6b19eeb387c22f399cbced89"
PINS = {
    "experiments/jobs/targeted_type_bank_generic_causal_budget_v3.py":
        "f16437e30bac391c36b29130e92d96e7b9f0a748e21a5d3777a61b17049dfcf1",
    "scripts/prepare_targeted_type_bank_generic_causal_budget_v3_20261007.py":
        "d1fe79853ff532f18ca79c700c8a982f1e8b90d926d07c60244551fbb5d36d82",
    "experiments/jobs/targeted_route_temporal_causal.py":
        "5db2aa0c44cba265960de1551b24fb85288211cb8acc89bbb45fd882366d2908",
    "scripts/prepare_targeted_route_temporal_causal_20261007.py":
        "7f340ce4b8320b44b348c225511685a19f9aa9ffc5aa285d03db4c871c1afbcd",
}
PAIR_ID = "key_bound_shortest_route__p01"
STATUS = "verified_FULL_separate_ON8192_original_OFF_L55_native_causal_development_v3"
TEMPORAL_STATUS = "verified_FULL_fixed_K24_temporal_coverage_diagnostic"
LIMIT = (
    "이미 관찰한 발견용(DISC) 경로 문제 한 쌍과 같은 계열 전제 변경 문항 하나. "
    "원 오답13은 지정 함정 후보와 다른 OTHER. 은행/강도는 고정이며 새 특징·최적 강도·"
    "최적 층을 찾는 실험이 아님. 전제 변경 문항은 선정에 사용하지 않음. "
    "원 ON4096 잘림은 유지하고, 별도 ON8192에서 정답10이 완결된 근거로만 후보를 허용. "
    "개입은 추론 출력 없는 OFF64, 현재 입력의 자체 양수 활성만 억제. "
    "기술 감사 통과와 정답 개선은 별개. 전체 유형 공통 특징·독립 일반화·전체 성능 개선은 미확인."
)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            + "\n").encode("utf8")


def typed(a, b):
    return encoded(a) == encoded(b)


def full_bytes(run, proof):
    """Stdlib byte verification only; it does not repeat SAE numerical science."""
    receipt = json.loads((run / "collection_receipt.json").read_bytes())
    execution = json.loads((run / "exec_status.json").read_bytes())
    status = json.loads((run / "collection_status.json").read_bytes())
    archive_raw = (run / "artifacts.zip").read_bytes()
    if (receipt.get("scope") != "full" or not typed(execution.get("returncode"), 0)
            or execution.get("done_marker_seen") is not True or execution.get("failure_codes") != []
            or status.get("compute_status") != "validated_complete"
            or receipt.get("archive_sha256") != sha(archive_raw)
            or receipt.get("archive_sha256") != proof.get("archive_sha256")
            or not typed(receipt.get("archive_bytes"), len(archive_raw))):
        raise ValueError("Genuine_complete_full_archive_and_recorded_proof_required")
    manifest = json.loads((run / "artifacts/artifact_manifest.json").read_bytes())
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
    if (not typed(config, json.loads((run / "artifacts/config_snapshot.json").read_bytes()))
            or config["run"]["name"] != proof.get("run_name")
            or manifest.get("run_name") != proof.get("run_name")
            or manifest.get("job") != proof.get("job")
            or not typed(manifest.get("job_returncode"), 0)
            or manifest.get("remote_run_dir")
            != config["remote"]["output_root"] + "/" + proof["run_name"]):
        raise ValueError("Exact_recorded_run_config_and_remote_identity_required")
    members = {}
    for entry in manifest["files"]:
        name = entry.get("name")
        if (not isinstance(name, str) or Path(name).name != name or name in members
                or type(entry.get("size")) is not int):
            raise ValueError("Unique_regular_remote_artifact_names_required")
        members[name] = entry
    with zipfile.ZipFile(run / "artifacts.zip") as z:
        if (z.testzip() is not None or len(z.namelist()) != len(set(z.namelist()))
                or set(z.namelist()) != set(members) | {"artifact_manifest.json"}):
            raise ValueError("Every_full_ZIP_member_once_with_valid_CRC_required")
        hashes = {}
        for name in z.namelist():
            raw = (run / "artifacts" / name).read_bytes()
            if z.read(name) != raw:
                raise ValueError("Archive_and_unpacked_bytes_changed")
            hashes[name] = sha(raw)
            if name != "artifact_manifest.json" and (
                    members[name]["sha256"] != hashes[name] or members[name]["size"] != len(raw)):
                raise ValueError("Remote_SHA_or_size_changed")
    if not typed(hashes, proof.get("artifact_file_sha256")):
        raise ValueError("All_recorded_scientific_member_hashes_required")
    return receipt


def presentation_data(proof, asset, rows, attempts, *, temporal=False):
    if (proof.get("status") != (TEMPORAL_STATUS if temporal else STATUS)
            or any(proof.get(k) is not True for k in ("technical_completed", "causal_protocol_gate",
                "identity_passed", "source_replay_passed", "source_weight_identity_passed",
                "restoration_passed", "FULL_all_member_hashes_verified"))
            or not typed(proof.get("layer"), 55) or not typed(asset.get("alpha"), 1.25)):
        raise ValueError("Verified_own_L55_native_wholeanswer_protocol_required")
    cases = {c["case_id"]: c for c in asset["cases"]}
    expected_cases = {PAIR_ID + "__" + c for c in ("trap", "clean", "counterfactual")}
    if len(asset["cases"]) != 3 or set(cases) != expected_cases:
        raise ValueError("Exact_route_DISC_pair_and_CF_required")
    lookup = {(r["case_id"], r["arm"]): r for r in rows}
    available = {(a["case_id"], a["arm"]) for a in attempts
                 if a["status"] in {"completed", "aliased"}}
    aliases = sum(a["status"] == "aliased" for a in attempts)
    unavailable = sum(a["status"] == "unavailable" for a in attempts)
    actual = sum(r["generation_calls"] for r in rows)
    if (len(lookup) != len(rows) or set(lookup) != available
            or len({(a["case_id"], a["arm"]) for a in attempts}) != len(attempts)
            or len(attempts) != (30 if temporal else 21)
            or actual != (30 if temporal else 19) or aliases != (0 if temporal else 2)
            or unavailable != 0 or any(type(r.get("generation_calls")) is not int
                or r["generation_calls"] not in (0, 1) for r in rows)):
        raise ValueError("All_actual_alias_unavailable_denominators_required")
    result = []
    for attempt in attempts:
        cid, arm = attempt["case_id"], attempt["arm"]
        row = lookup[cid, arm]
        before = lookup[cid, "baseline"]
        if (type(row.get("valid_complete_answer")) is not bool
                or type(row.get("hit_max_tokens")) is not bool):
            raise ValueError("Typed_wholeanswer_completion_required")
        valid = row["valid_complete_answer"]
        result.append({"case_id": cid, "condition": cases[cid]["condition"], "arm": arm,
            "status": attempt["status"], "before_answer": before["answer"],
            "before_label": before["answer_label"], "after_answer": row["answer"],
            "after_label": row["answer_label"], "correct_answer": cases[cid]["correct_answer"],
            "valid_complete_answer": valid, "hit_max_tokens": row["hit_max_tokens"],
            "raw_text": row["raw_text"], "prompt_token_ids": row["prompt_token_ids"],
            "generated_token_ids": row["generated_token_ids"],
            "generation_calls": row["generation_calls"],
            "nonzero_edit_steps": row.get("nonzero_edit_steps"),
            "correct_preserved": before["answer_label"] == "correct"
                and valid and row["answer_label"] == "correct",
            "wrong_to_correct": before["answer_label"] in {"lure", "other"}
                and valid and row["answer_label"] == "correct",
            "correct_to_noncorrect": before["answer_label"] == "correct"
                and not (valid and row["answer_label"] == "correct")})
    return {"protocol": "temporal" if temporal else "prefill_only",
        "run_name": proof["run_name"], "archive_sha256": proof["archive_sha256"],
        "planned_conditions": len(attempts), "actual_generations": actual,
        "alias_conditions": aliases, "unavailable_conditions": unavailable,
        "examples": [{"condition": c["condition"], "question_verbatim": c["question"],
                      "correct_answer": c["correct_answer"]} for c in asset["cases"]],
        "conditions": result, "scientific_proof": proof,
        "interpretation_limit": LIMIT, "transfer_authority_granted": False,
        "feature_or_strength_selected_from_temporal_results": False}


def read_actual(run_dir, *, temporal=False, root=ROOT, plan=None, state=None):
    root = Path(root).resolve()
    run = Path(run_dir)
    run = run.resolve() if run.is_absolute() else (root / run).resolve()
    if not run.is_relative_to(root / "results/runs"):
        raise ValueError("Existing_repository_run_only")
    if any(sha((root / p).read_bytes()) != expected for p, expected in PINS.items()):
        raise ValueError("Current_frozen_source_code_required")
    if temporal:
        from scripts import prepare_targeted_route_temporal_causal_20261007 as auditor
        proof = auditor.audit_run(run, root=root, plan=plan, state=state)
        authority = "fresh_own_temporal_scientific_FULL_audit"
    else:
        if run != (root / SOURCE_RUN).resolve():
            raise ValueError("Only_exact_completed_prefill_reference")
        raw = (run / "analysis.json").read_bytes()
        if sha(raw) != SOURCE_ANALYSIS_SHA:
            raise ValueError("Pinned_previously_completed_scientific_proof_changed")
        proof = json.loads(raw)
        authority = "pinned_previously_completed_FULL_science_proof_not_new_SAE_recalculation"
    receipt = full_bytes(run, proof)
    raw_asset = (run / "artifacts/original_cohort.json").read_bytes()
    asset = json.loads(raw_asset)
    for p, expected in asset["source_code_sha256"].items():
        if sha((root / p).read_bytes()) != expected:
            raise ValueError("Frozen_executed_source_closure_changed")
    with zipfile.ZipFile(run / "source.zip") as z:
        if z.testzip() is not None or len(z.namelist()) != len(set(z.namelist())):
            raise ValueError("Original_uploaded_source_CRC_or_uniqueness_changed")
        for p in asset["source_code_sha256"]:
            if z.namelist().count(p) != 1 or z.read(p) != (root / p).read_bytes():
                raise ValueError("Uploaded_source_recipe_changed")
        config = tomllib.loads((run / "config.toml").read_text(encoding="utf8"))
        config_path = "experiments/configs/" + proof["run_name"] + ".toml"
        if z.namelist().count(config_path) != 1 or z.read(config_path) != (
                run / "config.toml").read_bytes():
            raise ValueError("Exact_uploaded_run_config_required")
        for path_key, hash_key in (("cohort_path", "cohort_sha256"),
                                   ("anchor_path", "anchor_sha256")):
            path = config["provenance"][path_key]
            if (z.namelist().count(path) != 1
                    or sha(z.read(path)) != config["provenance"][hash_key]):
                raise ValueError("Exact_uploaded_cohort_and_anchor_bytes_required")
        if not typed(json.loads(z.read(config["provenance"]["cohort_path"])), asset):
            raise ValueError("Uploaded_cohort_and_recorded_cases_required")
    rows, attempts = (json.loads((run / "artifacts" / p).read_bytes())
                      for p in ("response_ledger.json", "attempt_ledger.json"))
    item = presentation_data(proof, asset, rows, attempts, temporal=temporal)
    item.update(authority_scope=authority, source_run_directory=run.relative_to(root).as_posix(),
        config_sha256=sha((run / "config.toml").read_bytes()),
        source_zip_sha256=sha((run / "source.zip").read_bytes()),
        collection_receipt_sha256=sha((run / "collection_receipt.json").read_bytes()),
        source_scientific_proof_sha256=sha(encoded(proof)),
        recorded_scientific_proof_file_sha256=SOURCE_ANALYSIS_SHA if not temporal else None,
        actual_full_receipt=receipt, current_code_sha256=PINS)
    return item


def answer(row):
    suffix = " · 잘림" if row["hit_max_tokens"] else (
        " · 출력 오류" if not row["valid_complete_answer"] else "")
    return str(row["after_answer"]) + suffix


def landing(items):
    if not items or len({i["protocol"] for i in items}) != len(items):
        raise ValueError("One_reference_and_at_most_one_new_temporal_result")
    displays = []
    for item in items:
        lookup = {(r["condition"], r["arm"]): r for r in item["conditions"]}
        for arm in sorted({r["arm"] for r in item["conditions"]} - {"baseline", "identity"}):
            title = arm.replace("decode_only", "생성 중만").replace(
                "prefill_and_decode", "입력 마지막 + 생성 중")
            if item["protocol"] == "prefill_only":
                title = "입력 마지막만 · " + title
            values = [f"{lookup[c, arm]['before_answer']} → {answer(lookup[c, arm])}"
                      for c in ("trap", "clean", "counterfactual")]
            displays.append((title, *values))
    rows = "".join("<tr>" + "".join("<td>" + html.escape(v) + "</td>" for v in r)
                   + "</tr>" for r in displays)
    cards = "".join("<article><h3>" + {"trap": "함정용 문장", "clean": "같은 사실 · 정돈",
        "counterfactual": "전제 변경"}[e["condition"]] + "</h3><p class='bubble'>"
        + html.escape(e["question_verbatim"]) + "</p><p>정답 " + html.escape(e["correct_answer"])
        + "</p></article>" for e in items[0]["examples"])
    totals = " / ".join(
        f"{i['protocol']}: 계획{i['planned_conditions']} · 실제{i['actual_generations']}"
        + f" · 재사용{i['alias_conditions']} · 확보 불가{i['unavailable_conditions']}"
        for i in items)
    links = "".join(f"<li><a href='{html.escape(i['export_name'])}'>{html.escape(i['protocol'])}"
                    " 원본·SHA·과학 판정</a></li>" for i in items)
    temporal = next((i for i in items if i["protocol"] == "temporal"), None)
    conclusion = "입력 마지막에서만 K8/K24를 억제했을 때 원 오답13 교정 없음. 대조10·CF3 유지."
    if temporal:
        main = [r for r in temporal["conditions"]
                if r["condition"] == "trap" and r["arm"].endswith(":K24")]
        rescued = sum(r["wrong_to_correct"] for r in main)
        conclusion += (
            f" 같은 함정 1개에 사전 고정한 생성 시점 2조건을 비교했고, "
            f"그중 {rescued}/2조건에서 13→10으로 교정. 독립 문항 2개가 아님."
        )
    else:
        conclusion += " 생성 시점 비교 결과는 아직 이 표의 분모에 포함하지 않음."
    document = ("<!doctype html><html lang='ko'><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>경로 문제 · 개입 시점</title>"
        "<style>body{font:16px/1.65 Malgun Gothic,Arial;max-width:1120px;"
        "margin:32px auto;padding:0 20px;"
        "color:#243042;background:#fafbfc}table{border-collapse:collapse;width:100%;background:white}"
        "th,td{padding:9px;border-bottom:1px solid #dfe5ed;text-align:left}th{background:#edf2f7}"
        ".cases{display:grid;grid-template-columns:repeat(auto-fit,minmax(310px,1fr));gap:16px}"
        "article{background:white;border:1px solid #dde5ef;border-radius:12px;padding:16px}"
        ".bubble{background:#edf4fa;border-radius:14px;padding:14px;white-space:pre-wrap}"
        "a{color:#235c95}.scroll{overflow-x:auto}</style>"
        "<h1>경로 문제 · 같은 특징, 다른 개입 시점</h1>"
        "<p>55층 후보 K24·강도1.25 고정. 숫자 답을 쓰기 전 한 번만 억제하는 경우와 "
        "답을 생성하는 동안 자기 활성에 매번 적용하는 경우 비교. "
        "숫자1을 기다려 적용하는 규칙이 아님.</p>"
        "<p><strong>" + html.escape(totals) + "</strong></p><h2>실제 답 · 개입 전 → 후</h2>"
        "<div class='scroll'><table><tr><th>개입/대조</th><th>함정 · 정답10</th>"
        "<th>대조 · 정답10</th><th>전제 변경 · 정답3</th></tr>" + rows + "</table></div>"
        "<p>새 무작위3방향은 각자의 생성 경로에서 그 순간 K24를 적용했다면 생겼을 수정량에 맞춤. "
        "K24 경로와 동일 토큰·동일 숨은 상태를 갖는 대조라는 뜻은 아님.</p><h2>현재 확인</h2><p>"
        + html.escape(conclusion) + "</p><p>" + html.escape(LIMIT) + "</p><h2>원문 예시</h2>"
        "<div class='cases'>" + cards + "</div><h2>감사·원본 보존</h2><p>입력 마지막 실험은 "
        "이미 완료된 FULL 과학 판정의 정확한 SHA를 고정하고, 이번 렌더링에서 ZIP 전체·현재 동결 "
        "코드를 다시 확인. 새로운 SAE 수치 재검증으로 부르지 않음. 생성 시점 실험은 별도 "
        "자체 FULL 감사 통과 후만 포함. 원 데이터·실행 기록 변경 없음.</p><ul>" + links
        + "</ul><p><a href='../report.html'>전체 결과</a></p></html>")
    readme = "\n".join(["# 경로 문제 · 개입 시점", "", "[표·문제 말풍선](report.html)", "",
        totals, "", conclusion, "", "원 입력 마지막 실험: 21조건/19실생성/2물리동일 재사용. "
        "이를 새 생성 시점 조건으로 반복하지 않음.", "", LIMIT, "",
        "무작위 대조는 각자 경로의 가상 K24 수정량에 맞춤. 원본 JSON/실행 파일 수정 없음.", ""])
    return document, readme


def save(items, *, root=ROOT):
    output = Path(root) / OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    for item in items:
        item["export_name"] = item["protocol"] + "_" + item["archive_sha256"][:12] + ".json"
        path = output / item["export_name"]
        raw = encoded(item)
        if path.exists() and path.read_bytes() != raw:
            raise ValueError("Existing_scientific_export_immutable")
        path.write_bytes(raw)
    document, readme = landing(items)
    (output / "report.html").write_text(document, encoding="utf8")
    (output / "README.md").write_text(readme, encoding="utf8")
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--temporal-run")
    p.add_argument("--queue", type=Path)
    p.add_argument("--state", type=Path)
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    plan = json.loads(args.queue.read_bytes()) if args.queue else None
    state = json.loads(args.state.read_bytes()) if args.state else None
    items = [read_actual(SOURCE_RUN)]
    if args.temporal_run:
        items.append(read_actual(args.temporal_run, temporal=True, plan=plan, state=state))
    result = {"verified_results": len(items), "GPU_calls": 0,
              "new_SAE_numerical_audit_for_old_reference": False}
    if args.save:
        result["output_directory"] = str(save(items))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
