"""Present only freshly FULL-audited warranty DISC interventions; no generation."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUTPUT = "results/analysis/presentation/2026-10-07/generic_causal"
AUDITOR_PATH = "scripts/prepare_targeted_type_bank_generic_causal_v2_20261007.py"
AUDITOR_SHA = "28e735b2d6306cb248fb5577b3a965b81e74d0b15942163c353b8fb8ed15d77f"
DRIVER_PATH = "experiments/jobs/targeted_type_bank_generic_causal_v2.py"
DRIVER_SHA = "4b344b5d43c481305ba5ebe7847ddf1b226f8052c1d52ef3d324e6b56ce84a4e"
STATUS = "verified_FULL_generic_family_metadata_v2_native_BF16_causal_development"
PAIR_ID = "warranty_exclusion_precedence__p01"
LAYERS = (47, 55, 63)
RANDOM_ARMS = ("RD_19101", "RD_19102", "RD_19103")
LIMIT = (
    "합성 개발 문항 한 계열·발견용(DISC) 쌍 하나. 원 오답4는 지정 함정 후보12와 다른 "
    "OTHER이며, 익숙한 함정 답을 억제한 증거로 바꾸어 부르지 않음. "
    "각 층의 자체 SAE 특징과 현재 입력의 양수 활성만 억제. K8/K24는 특징 후보 수이며 "
    "독립 문제·반복 수가 아님. 고정 강도1.25·추론 출력 없이 숫자 답 비교. "
    "무작위3방향은 K24의 실제 BF16 수정량에 맞춘 대조이며 의미·활성 개수까지 일치하지 않음. "
    "CF는 전제를 바꾼 같은 계열 문항으로 특징/강도 선정에 사용하지 않음. "
    "전체 유형의 공통 특징·최소 특징 집합·최적층·정상 산술 보존·독립 최종 검증은 미확인. "
    "원 행동 workflow 실패 기록은 유지하고, FULL 원본을 별도 좁은 감사로 확인. "
    "원 historical named-weight snapshot 부재는 그대로이며 "
    "현재 런의 초기/최종 가중치 연속성과 구분."
)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            + "\n").encode("utf8")


def typed_equal(a, b):
    return encoded(a) == encoded(b)


def presentation_data(proof, asset, rows, attempts):
    gates = ("technical_completed", "causal_protocol_gate", "identity_passed",
             "source_replay_passed", "source_weight_identity_passed", "restoration_passed",
             "FULL_all_member_hashes_verified")
    if proof.get("status") != STATUS or any(proof.get(k) is not True for k in gates):
        raise ValueError("Fresh_frozen_generic_V2_strict_FULL_audit_required")
    layer = proof.get("layer")
    if (type(layer) is not int or layer not in LAYERS
            or not typed_equal(asset.get("layer_zero_based"), layer)
            or not typed_equal(asset.get("alpha"), 1.25)
            or asset.get("stage") != "discovery_causal"
            or asset.get("behavior_gate") != "B_OTHER"
            or asset.get("bank_scope") != "family_exploratory_candidate"):
        raise ValueError("Own_layer_one_OTHER_DISC_fixed_alpha_scope_required")
    cases = {c["case_id"]: c for c in asset["cases"]}
    if (len(cases) != 3 or len(asset["cases"]) != 3
            or set(cases) != {PAIR_ID + "__" + c for c in ("trap", "clean", "counterfactual")}
            or any(c["pair_id"] != PAIR_ID or c["primary_type"] != "premise"
                   or c["split"] != ("safety_only" if c["condition"] == "counterfactual"
                                    else "discovery") for c in cases.values())):
        raise ValueError("One_warranty_DISC_pair_and_one_safety_CF_only")
    bank_arms = {}
    for bank in asset["banks"]:
        widths = bank["requested_widths"]
        if (not widths or any(type(w) is not int or w not in (8, 24) for w in widths)
                or len(set(widths)) != len(widths)):
            raise ValueError("Explicit_K8_K24_width_aliases_required")
        arm = "K24" if 24 in widths else "K8"
        if arm in bank_arms:
            raise ValueError("Duplicate_canonical_bank_arm")
        bank_arms[arm] = bank
    if "K24" not in bank_arms:
        raise ValueError("K24_reference_bank_required")
    arms = ("baseline", "identity", *bank_arms, *RANDOM_ARMS)
    planned = [(a["case_id"], a["arm"]) for a in attempts]
    expected = {(cid, arm) for cid in cases for arm in arms}
    lookup = {(r["case_id"], r["arm"]): r for r in rows}
    available = {(a["case_id"], a["arm"]) for a in attempts
                 if a["status"] in {"completed", "aliased"}}
    actual = sum(r.get("generation_calls", -1) for r in rows)
    unavailable = sum(a["status"] == "unavailable" for a in attempts)
    aliases = sum(a["status"] == "aliased" for a in attempts)
    if (len(planned) != len(expected) or len(set(planned)) != len(planned)
            or set(planned) != expected or len(lookup) != len(rows) or set(lookup) != available
            or any(a["status"] not in {"completed", "aliased", "unavailable"} for a in attempts)
            or any(type(r.get("generation_calls")) is not int
                   or r["generation_calls"] not in (0, 1) for r in rows)
            or not typed_equal(proof.get("counts"), {"cases": 3, "baselines": 3,
                "interventions": actual - 3, "planned_conditions": len(expected),
                "unavailable": unavailable, "aliases": aliases})
            or not typed_equal(proof.get("n_generated_conditions"), actual)
            or not typed_equal(proof.get("n_response_conditions"), len(rows))):
        raise ValueError("Exact_planned_actual_alias_unavailable_denominators_required")
    for cid in cases:
        for arm in ("baseline", "identity"):
            if (cid, arm) not in lookup or lookup[cid, arm]["generation_calls"] != 1:
                raise ValueError("Actual_baseline_and_identity_for_each_recipient_required")
    result = []
    for attempt in attempts:
        cid, arm = attempt["case_id"], attempt["arm"]
        case, row, before = cases[cid], lookup.get((cid, arm)), lookup[cid, "baseline"]
        geometry = attempt.get("control_geometry", {})
        l2 = row.get("actual_edit_l2") if row else None
        if row is not None and (type(l2) not in (float, int) or not math.isfinite(l2) or l2 < 0):
            raise ValueError("Finite_nonnegative_actual_physical_norm_required")
        valid = row is not None and row.get("valid_complete_answer") is True
        correct = valid and row.get("answer_label") == "correct"
        before_correct = (before.get("valid_complete_answer") is True
                          and before["answer_label"] == "correct")
        result.append({
            "case_id": cid, "condition": case["condition"], "arm": arm,
            "status": attempt["status"], "correct_answer": case["correct_answer"],
            "designated_foil": case["lure_answer"],
            "before_answer": before["answer"], "before_label": before["answer_label"],
            "after_answer": row["answer"] if row else None,
            "after_label": row["answer_label"] if row else "unavailable",
            "raw_text_verbatim": row["raw_text"] if row else None,
            "valid_complete_answer": row.get("valid_complete_answer") if row else None,
            "hit_max_tokens": row.get("hit_max_tokens") if row else None,
            "wrong_to_correct": bool(not before_correct and correct and l2 > 0),
            "designated_foil_to_correct": bool(before["answer_label"] == "lure"
                                               and correct and l2 > 0),
            "OTHER_to_correct": bool(before["answer_label"] == "other" and correct and l2 > 0),
            "original_correct_preserved": bool(before_correct and correct),
            "original_correct_harmed": bool(before_correct and row is not None and not correct),
            "quantized_noop": l2 == 0 if row else None,
            "actual_generation_calls": row["generation_calls"] if row else 0,
            "alias_of_condition_key": row.get("alias_of_condition_key") if row else None,
            "actual_edit_l2": l2,
            "active_positive_features": len(geometry.get("active_features", []))
                if arm in bank_arms else None,
            "norm_target_arm": geometry.get("target_arm"),
            "norm_target_l2": geometry.get("target_l2"),
            "norm_relative_gap": geometry.get("relative_gap"),
            "norm_control_available": geometry.get("available") if arm in RANDOM_ARMS else None,
        })
    endpoints = []
    for arm in (*bank_arms, *RANDOM_ARMS):
        own = [r for r in result if r["arm"] == arm]
        trap = next(r for r in own if r["condition"] == "trap")
        endpoints.append({"arm": arm,
            "trap_opportunities": 1 if trap["before_label"] in {"other", "lure"} else 0,
            "available_trap_conditions": int(trap["status"] != "unavailable"),
            "trap_rescue": int(trap["wrong_to_correct"]),
            "clean_preserved": sum(r["original_correct_preserved"] for r in own
                                   if r["condition"] == "clean"),
            "CF_preserved": sum(r["original_correct_preserved"] for r in own
                                if r["condition"] == "counterfactual"),
            "original_correct_harmed": sum(r["original_correct_harmed"] for r in own),
            "invalid_or_truncated": sum(r["status"] != "unavailable"
                and r["valid_complete_answer"] is not True for r in own),
            "norm_control_available_cases": sum(r["norm_control_available"] is True for r in own),
            "nominal_width": len(bank_arms[arm]["feature_ids"]) if arm in bank_arms else None,
            "requested_widths": bank_arms[arm]["requested_widths"] if arm in bank_arms else None})
    bank_success = any(e["trap_rescue"] and e["clean_preserved"] for e in endpoints
                       if e["arm"] in bank_arms)
    return {
        "schema_version": 1, "kind": "warranty_SINGLE_DISC_own_SAE_candidate_causal",
        "run_name": proof["run_name"], "source_run_directory": proof["run_directory"],
        "source_archive_sha256": proof["archive_sha256"], "layer_zero_based": layer,
        "unique_inputs": 3, "semantic_families": 1, "DISC_pairs": 1, "alpha": 1.25,
        "planned_conditions": len(expected), "actual_native_generations": actual,
        "aliased_conditions": aliases, "unavailable_conditions": unavailable,
        "new_model_generation_calls": 0, "source_code_sha256": asset["source_code_sha256"],
        "source_original_workflow_evidence": [r.get("original_workflow_evidence")
                                               for r in asset["source_runs"]],
        "original_failed_workflow_preserved": True,
        "source_recipe": {k: asset[k] for k in ("behavior_gate", "bank_scope", "encoder_protocol",
            "source_model_regime", "historical_named_snapshot_claimed", "sae_checkpoint_receipt")},
        "existing_scientific_proof": proof, "bank_recipe": asset["banks"],
        "examples": [{"case_id": c["case_id"], "condition": c["condition"],
                      "question_verbatim": c["question"], "correct_answer": c["correct_answer"]}
                     for c in asset["cases"]],
        "conditions": result, "endpoints": endpoints,
        "DISC_bank_rescue_and_clean_preservation_observed": bank_success,
        "transfer_authority_granted": False, "independent_final_validation": False,
        "whole_type_common_feature_established": False, "normal_arithmetic_tested": False,
        "interpretation_limit": LIMIT,
    }


def read_actual(run_dir, *, root=ROOT, plan=None, state=None, checkpoint=None):
    root = Path(root).resolve()
    if any(digest((root / p).read_bytes()) != sha
           for p, sha in ((AUDITOR_PATH, AUDITOR_SHA), (DRIVER_PATH, DRIVER_SHA))):
        raise ValueError("Frozen_V2_auditor_and_runner_required")
    from scripts import prepare_targeted_type_bank_generic_causal_v2_20261007 as auditor

    run = auditor.planner.repository_run(run_dir, root)
    proof = auditor.audit_run(run, root=root, plan=plan, state=state, checkpoint=checkpoint)
    names = ("original_cohort.json", "response_ledger.json", "attempt_ledger.json")
    values = []
    for name in names:
        raw = (run / "artifacts" / name).read_bytes()
        if digest(raw) != proof["artifact_file_sha256"][name]:
            raise ValueError("Post_FULL_scientific_audit_member_changed")
        values.append(json.loads(raw))
    return presentation_data(proof, *values)


def format_answer(row):
    if row["status"] == "unavailable":
        return "확보 불가"
    suffix = " · 길이 제한" if row["hit_max_tokens"] else (
        " · 출력 오류" if row["valid_complete_answer"] is not True else "")
    return str(row["after_answer"]) + suffix


def landing(items):
    if len({i["layer_zero_based"] for i in items}) != len(items):
        raise ValueError("Same_layer_duplicate_is_not_new_evidence")
    display, links = [], []
    for item in sorted(items, key=lambda i: i["layer_zero_based"]):
        lookup = {(r["condition"], r["arm"]): r for r in item["conditions"]}
        for endpoint in item["endpoints"]:
            arm = endpoint["arm"]
            title = arm if arm not in RANDOM_ARMS else "무작위 " + arm[3:]
            if endpoint["requested_widths"] == [8, 24]:
                title = "K8/K24 동일 후보"
            answers = [f"{lookup[c, arm]['before_answer']} → {format_answer(lookup[c, arm])}"
                       for c in ("trap", "clean", "counterfactual")]
            label = (f"{endpoint['trap_rescue']}/1 교정 · "
                     f"대조 {endpoint['clean_preserved']}/1 · CF {endpoint['CF_preserved']}/1")
            display.append((f"{item['layer_zero_based']}층", title, *answers, label))
        links.append((item["export_name"], f"{item['layer_zero_based']}층 원본·감사·SHA"))
    total = sum(i["actual_native_generations"] for i in items)
    planned = sum(i["planned_conditions"] for i in items)
    aliases = sum(i["aliased_conditions"] for i in items)
    unavailable = sum(i["unavailable_conditions"] for i in items)
    bank_success = sum(i["DISC_bank_rescue_and_clean_preservation_observed"] for i in items)
    conclusion = ("후보 억제로 원 오답 교정이 관찰됨. 같은 DISC 문항의 탐색 결과이며 "
                  "새 문제 전이 권한은 별도 판정 필요." if bank_success else
                  "검증된 후보 억제에서 원 오답 교정 없음. 특징 활성 차이만으로 답을 바꾸기에 "
                  "충분하지 않았음. 전이 실험을 자동으로 밀어붙이지 않음.")
    cards = []
    if items:
        titles = {"trap": "함정용 문장", "clean": "같은 사실 · 순서 정돈",
                  "counterfactual": "전제 변경 · CF"}
        for example in items[0]["examples"]:
            cards.append("<article><h3>" + titles[example["condition"]] + "</h3><p class='bubble'>"
                + html.escape(example["question_verbatim"]) + "</p><p>정답 <strong>"
                + html.escape(example["correct_answer"]) + "</strong></p></article>")
    table = "".join("<tr>" + "".join("<td>" + html.escape(c) + "</td>" for c in r)
                    + "</tr>" for r in display)
    document = (
        "<!doctype html><html lang='ko'><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>함정 후보 특징 억제 · 보증 제외 조건</title><style>"
        "body{max-width:1180px;margin:32px auto;padding:0 20px;font-family:Malgun Gothic,Arial;"
        "color:#243042;background:#fafbfc;line-height:1.6}h1{font-size:28px}h2{font-size:22px}"
        "table{border-collapse:collapse;width:100%;background:white}td,th{padding:9px;"
        "border-bottom:1px solid #e3e8ee;text-align:left}th{background:#edf2f7}"
        ".scroll{overflow-x:auto}"
        ".cases{display:grid;grid-template-columns:repeat(auto-fit,minmax(310px,1fr));gap:16px}"
        "article{background:white;padding:16px;border:1px solid #e3e8ee;border-radius:12px}"
        ".bubble{padding:14px;background:#eff4fa;border-radius:14px;white-space:pre-wrap}"
        "a{color:#235c95}</style><h1>함정 후보 특징 억제 · 보증 제외 조건</h1>"
        "<p>함정·대조의 활성 차이로 뽑은 후보. 각 층의 자체 SAE 특징 중 현재 입력에서 "
        "켜진 양수 활성만 억제. 고정 강도1.25 · 추론 출력 없는 숫자 답.</p>"
        f"<p><strong>{len(items)}/3층 FULL 감사 완료 · 계획 {planned}조건 · 실제 {total}생성 · "
        f"동일 상태 재사용 {aliases}조건 · 확보 불가 {unavailable}조건</strong></p>"
        "<p>완료되지 않은 층은 성공·실패 분모에서 제외. 문항은 총3개, 독립 계열은1개.</p>"
        "<h2>실제 숫자 답 · 개입 전 → 후</h2><div class='scroll'><table><thead><tr>"
        "<th>층</th><th>후보/대조</th><th>함정 · 정답7</th><th>대조 · 정답7</th>"
        "<th>CF · 정답12</th><th>교정·보존 횟수</th></tr></thead><tbody>" + table
        + "</tbody></table></div><p>층마다 3입력×7조건=계획21조건. 짧은 동일 은행은 K8/K24 "
        "한 조건으로 합치고, 동일 BF16 상태만 실제 생성 없이 참조. "
        "원숫자 답·출력 오류·길이 제한 유지.</p>"
        "<p>무작위3방향은 입력별 K24의 실제 수정량에 맞춤. "
        "세 방향은 독립 문제나 반복 검증이 아님.</p>"
        "<h2>현재 결론</h2><p>" + conclusion + "</p><p>원 오답4는 지정 함정 후보12가 아닌 OTHER. "
        "한 DISC 쌍의 가족별 탐색이며 유형 공통 피처 발견·전체 성능 개선·"
        "정상 산술 보존은 미확인.</p>"
        "<h2>실험 문항</h2><div class='cases'>" + "".join(cards) + "</div>"
        "<h2>검증·원본 보존</h2><p>원 행동 workflow의 실패 기록은 유지. 별도 좁은 감사로 원96개 "
        "FULL 원본과 family 표기 경계를 검증한 뒤, "
        "새 개입 런을 실제 자체 층·원문·토큰·h0·head·물리 "
        "수정량·가중치 복원까지 재감사. 기술 감사 통과와 정답 교정은 다른 판정.</p><p>"
        + html.escape(LIMIT) + "</p><ul>"
        + "".join(f"<li><a href='{html.escape(p)}'>{html.escape(t)}</a></li>" for p, t in links)
        + "</ul><p><a href='../report.html'>전체 결과로 돌아가기</a></p></html>"
    )
    readme = "\n".join(["# 함정 후보 특징 억제 · 보증 제외 조건", "",
        "[표·원문 말풍선](report.html)", "",
        f"완료 {len(items)}/3층, 계획 {planned}조건/실제 {total}생성/"
        f"alias {aliases}/확보불가 {unavailable}.",
        "미완료층은 분모 제외. 1 DISC 쌍+CF =3입력,1계열. 원 오답4=OTHER,지정 후보12와 구분.", "",
        "| 층 | 조건 | 함정(정답7) | 대조(정답7) | CF(정답12) | 교정·보존 |",
        "| --- | --- | --- | --- | --- | --- |",
        *["| " + " | ".join(row) + " |" for row in display], "", conclusion, "", LIMIT, "",
        "기존 frozen generic V2 audit_run으로 FULL 재감사. 원 실패·source·큐·모델 생성 변경0.",
        *[f"- [{title}]({name})" for name, title in links], ""])
    return document, readme


def save_export(items, *, root=ROOT, output=OUTPUT):
    root = Path(root).resolve()
    destination = (root / output).resolve()
    if not destination.is_relative_to(root / "results/analysis/presentation"):
        raise ValueError("Dedicated_presentation_output_required")
    if len({item["layer_zero_based"] for item in items}) != len(items):
        raise ValueError("Same_layer_duplicate_is_not_new_evidence")
    destination.mkdir(parents=True, exist_ok=True)
    rendered = []
    for item in items:
        raw = encoded(item)
        name = (f"generic_warranty_L{item['layer_zero_based']}_"
                f"{item['source_archive_sha256'][:12]}_{digest(raw)[:12]}.json")
        path = destination / name
        if path.exists() and path.read_bytes() != raw:
            raise ValueError("Existing_immutable_scientific_export_changed")
        if not path.exists():
            path.write_bytes(raw)
        rendered.append({**item, "export_name": name})
    document, readme = landing(rendered)
    (destination / "report.html").write_text(document, encoding="utf8")
    (destination / "README.md").write_text(readme, encoding="utf8")
    return [str(destination / "report.html"), str(destination / "README.md")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", default=[])
    parser.add_argument("--checkpoint", action="append", default=[], metavar="LAYER=PATH")
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({"status": "waiting_no_verified_generic_causal_runs",
                          "generation_calls": 0}))
        return
    plan = json.loads(args.queue.read_bytes()) if args.queue else None
    state = json.loads(args.state.read_bytes()) if args.state else None
    paths = {}
    for value in args.checkpoint:
        layer, path = value.split("=", 1)
        layer = int(layer)
        if layer not in LAYERS or layer in paths:
            parser.error("unique own layer47/55/63 checkpoint required")
        paths[layer] = path
    items = []
    for run in args.run:
        asset = json.loads((Path(run) / "artifacts/original_cohort.json").read_bytes())
        layer = asset["layer_zero_based"]
        items.append(read_actual(run, plan=plan, state=state, checkpoint=paths.get(layer)))
    saved = save_export(items) if args.save else []
    print(json.dumps({"verified_layers": [i["layer_zero_based"] for i in items],
                      "actual_native_generations": sum(
                          i["actual_native_generations"] for i in items),
                      "planned_conditions": sum(i["planned_conditions"] for i in items),
                      "new_model_generation_calls": 0, "saved_paths": saved}))


if __name__ == "__main__":
    main()
