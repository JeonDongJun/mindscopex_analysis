"""Independent narrow readout audit and delivery for the frozen paired search."""
from __future__ import annotations
import csv
import hashlib
import json
import platform
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/cognitive_traps_paired_contrast_20261105"


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for part in iter(lambda: f.read(8*1024*1024), b""):
            h.update(part)
    return h.hexdigest()


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def write(p, obj):
    Path(p).write_text(json.dumps(obj, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


def main():
    results = load(OUT / "candidate_results.json")["candidates"]
    qualified = [r for r in results if r["qualified_contrast_candidate"]]
    with (OUT / "paired_activations_and_answers.csv").open(encoding="utf-8-sig", newline="") as f:
        pairs = list(csv.DictReader(f))
    assert len(pairs) == 30 * len(results)
    recomputed = []
    for r in results:
        pp = [p for p in pairs if int(p["selection_index"]) == r["selection_index"]]
        holdout = [p for p in pp if p["split"] != "feature_discovery" and p["clean_correct"] == "True"]
        rr = []
        for p in holdout:
            c, t = float(p["clean_coefficient"]), float(p["trap_coefficient"])
            ratio = (c-t)/(c+t) if c+t else 0.
            assert abs(ratio-float(p["ratio"])) < 1e-12
            rr.append(ratio)
        assert len(rr) == r["heldout"]["n"]
        assert sum(x > 1e-6 for x in rr) == r["heldout"]["positive"]
        if rr:
            assert abs(sum(rr)/len(rr)-r["heldout"]["mean_ratio"]) < 1e-12
        if r["qualified_contrast_candidate"]:
            assert len(rr) == 12 and min(rr) > 1e-6
            assert r["secondary_all_original_TSP"]["n"] == 0
        recomputed.append(r["selection_index"])
    old_path = ROOT / "results/cognitive_traps_type_features_20261103/report/features.json"
    old = load(old_path)["features"]
    old_qualified = {r["feature_namespace"] for r in old if r["interpretable_reproduced"]}
    overlap = [r["feature_namespace"] for r in qualified if r["feature_namespace"] in old_qualified]
    assert not overlap
    with (OUT / "checkpoint_type_scan.csv").open(encoding="utf-8-sig", newline="") as f:
        scans = list(csv.DictReader(f))
    assert len(scans) == 320*12
    assert len({r["checkpoint_id"] for r in scans}) == 320
    # Audit every selected identity against fit-first ranking independently.
    discovery = load(OUT / "discovery_layer_candidates.json")["rows"]
    keys = {(r["model_key"], r["family"], r["top_k"]) for r in results}
    for key in keys:
        pool = [r for r in discovery if (r["model_key"],r["family"],r["top_k"]) == key and r["fit_qualified"]]
        pool.sort(key=lambda r: (-r["discovery_mean_ratio"], -r["discovery_positive_fraction"], -r["discovery_type_specificity_gap"], r["discovery_prompt_end_centered_FVU"], -r["layer"], r["feature_id"]))
        expected, used = [], set()
        for r in pool:
            if r["layer"] in used:
                continue
            expected.append(r["feature_namespace"])
            used.add(r["layer"])
            if len(expected) == 2:
                break
        actual = [r["feature_namespace"] for r in results if (r["model_key"], r["family"], r["top_k"]) == key]
        assert actual == expected
    support = load(OUT / "summary.json")
    labels = {"sum_difference":"합계·차이", "denominator_switch":"분모 전환", "irrelevant_number":"무관한 수치", "reported_claim":"발언·사실 출처"}
    model_order = {m: i for i,m in enumerate(("2b", "9b", "27b", "35ba3b"))}
    ordered = sorted(qualified, key=lambda r:(model_order[r["model_key"]], r["family"], r["top_k"], r["bank_rank"]))
    lines = [
        "# 대조군–함정 활성 차이로 새로 찾은 SAE 후보",
        "",
        "2026-11-05. 기존 결과를 수정하지 않고 저장된 전층 positive TopK 활성값을 재분석했다. 새 LLM 추론·SAE 인코딩·steering은 수행하지 않았다.",
        "",
        "## 결과",
        "",
        "원본 CT-OR v2-30 영어 360상황의 4조건, 2B·9B·27B·35B-A3B의 320개 SAE를 검색했다. 발견용 데이터에서 132개를 새로 선정·고정한 뒤, 평가용 상황에서 60개는 차이 방향 기준을 재현했고 11개는 다중검정 보정까지 통과했다. 이 11개는 기존 최종 유형 공통 후보132개와 정확한 모델·SAE revision·층·feature 좌표가 겹치지 않는다.",
        "",
        "| 모델 | 발견용 선정 | 방향 재현 | 보정 포함 통과 | 통과 유형 |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for m in ("2b", "9b", "27b", "35ba3b"):
        r = next(r for r in support["model_summary"] if r["model"] == m)
        lines.append(f'| {m} | {r["selected"]} | {r["direction_reproduced"]} | {r["qualified"]} | {", ".join(labels[f] for f in r["qualified_types"])} |')
    lines += ["", "**현재 확인한 것은 ‘대조군에서 더 활성화되는 차이’다. 이 11개의 유형에는 원본의 확정 TSP가 없고, 함정·대조 모두 정답인 쌍에서도 차이가 반복된다. 따라서 함정답을 피하게 하는 feature로 해석하지 않는다.** 보강본175의 실제 함정 민감 쌍에서 활성 차이를 확인하고 개입해야 교정 가능성을 판단할 수 있다.", "", "## 통과한 정확한 좌표", "", "층은 0부터 센다. K50과 K100 및 다른 모델의 feature 번호를 같은 개념으로 묶지 않는다. 2B의 L21·1738이 두 K에서 나왔어도 두 SAE 좌표의 결과로 기록하며 의미적 동일성을 검증한 것은 아니다.", "", "| 모델 | 유형 | K | 층 | feature ID | 평가용 양의 차이 | 평가용 평균 r |", "| --- | --- | ---: | ---: | ---: | --- | ---: |"]
    for r in ordered:
        lines.append(f'| {r["model_key"]} | {labels[r["family"]]} | {r["top_k"]} | {r["layer"]} | {r["feature_id"]} | {r["heldout"]["positive"]}/{r["heldout"]["n"]} | {r["heldout"]["mean_ratio"]:.3f} |')
    lines += [
        "", "## 후보를 고른 방법", "",
        "같은 상황의 clean과 trap을 짝지었다. 발견용18상황 중 clean 답이 기존 의미 채점에서 확정 정답인 쌍만 사용했다. trap은 정답일 수도 있으므로 실제 오답 특이성을 주장하지 않는다. 이 쌍이9개 미만인 유형·모델은 후보 선정에서 제외했다. 48개 모델×유형 조합 중33개가 발견용 지원 조건을 충족했다. 2B는 무관한 수치·발언 출처2유형만 지원했다.",
        "",
        "주 분석은 이전과 같은 prompt_end의 post-decoder residual이다. 실제 입력 마지막 토큰은 assistant prefix의 줄바꿈이며 문항의 마지막 단어와 다르다. 선택에 생성 후 활성값은 사용하지 않았다.",
        "",
        "a가 positive TopK feature 계수일 때 r=(a_clean−a_trap)/(a_clean+a_trap), 둘 다0이면 r=0이다. feature마다 계수 스케일이 다른 문제를 줄이기 위해 이 비율로 순위를 매겼다. r=.5가 정답률50%나 활성값50% 증가를 뜻하지 않는다. 두 값이 양수라면 a_clean/a_trap=3일 때 r=.5이며, r=1은 trap의 TopK 계수가0이고 clean은 양수인 경우다. 저장된 TopK에 없으면0으로 취급하며 raw encoder 계수까지0이라는 뜻은 아니다.",
        "",
        "발견용 지원 쌍 중2/3 이상에서 양의 차이, 평균 r≥.2, 다른 유형의 대조군 정답 쌍 평균보다 r이.1 이상 큰 후보를 검색했다. SAE 전체 복원 기준(FVU≤1·평균 cosine≥.5)을 먼저 적용하고 모델·유형·K별 서로 다른 층에서 최대2개를 선정했다. 기존 실험의 상위 선정 뒤 fit 필터를 적용한 방식과 다르다. fit는 발견용864입력의 기존 지표이며 개별 feature의 의미·인과 품질을 보증하지 않는다.",
        "",
        "후보 좌표를 동결한 뒤 validation6상황·reserved_test6상황의 대조군 정답 쌍에서 평가했다. 각 분할 최소3쌍, 합계8쌍 이상, 각 분할2/3 이상 양의 차이, 합계 평균 r≥.2를 요구했다. 양의 차이의 정확 단측 이항 검정에서 동률은 실패로 세고, 사전에 정한 최대192가설에 대해 Holm 보정을 적용했다. 실제 선정132개 외 빈60슬롯은 p=1로 처리했다. 통과11개 모두12/12 양의 차이이며 보정 p=.046875다. 이는 독립적인12상황을 feature마다 재사용한 것이며 feature·조건 수를 독립 표본 수에 더하지 않았다.",
        "",
        "새 후보를 고르는 데 평가용 대비값은 사용하지 않았지만, 기존18/6/6 분할은 이미 다른 분석에 쓰였다. 이번 결과를 새로운 독립 데이터에서 확인한 성과로 보고하지 않는다. 12상황의 작은 평가 표본과 보정 때문에 기준은 엄격하며, 미통과가 차이의 부재를 입증하지 않는다.",
        "", "## 남은 해석과 다음 검증", "",
        "유형별 다른 전제·문장 틀을 독립적으로 늘리지 않았으므로 목록형 표현, 질문 단어, 길이 등과 추론의 차이를 분리하지 못한다. 다른 유형 대비 차이 조건은 유형 전체에 공통인 단순 형식 효과를 줄이지만, 유형 고유 형식 효과는 제거하지 못한다. 부차적으로 counterfactual 대비, user_end 대비, 길이 차이와의 상관, trap·clean 모두 정답인 쌍, 확정 TSP의 지원 수를 기록했고 이 부차 지표로 후보를 교체하지 않았다.",
        "",
        "보강본175상황의 전층 SAE 활성은 저장되어 있지 않다. 따라서 이번 후보는 보강본에서 발견·검증한 후보가 아니다. 원본 확정 TSP는9B 범주 포함 관계1상황뿐인데, 그 유형의 새 후보는 보정 포함 기준을 통과하지 못했다. 해당1상황에서 양의 대비가 나온 탐색 후보는 별도 기록돼 있지만 표본1개로 일반화하지 않는다.",
        "",
        "후속 실험에서는 보강본의 모델별 TSP와 새 문장 틀에서 이 고정 후보들의 활성 차이를 먼저 확인해야 한다. 그 후 대조군에서 관찰한 수준으로 feature 기여를 올리는 개입, 단독·결합·크기 일치 난수 방향을 비교하고, 대조군·반사실 정답 유지까지 평가해야 한다. 대조군 상태를 직접 쓰는 개입은 원인 확인용 oracle 실험이며 배포 가능한 교정 정책과 구분한다.",
        "",
        "2B·9B·35B는 Base용 SAE 전이 한계가 있고27B도 SAE 학습 당시 weight revision이 공개되어 있지 않다. 35B-A3B는 MoE로 총35B·활성 약3B이며 dense35B와 구분한다.",
        "", "## 파일", "",
        "- [실제 질문·답·활성값 탐색기](../results/cognitive_traps_paired_contrast_20261105/report.html)",
        "- [후보132개와 평가 수치 CSV](../results/cognitive_traps_paired_contrast_20261105/candidates.csv)",
        "- [30상황씩의 실제 쌍·응답·계수 CSV](../results/cognitive_traps_paired_contrast_20261105/paired_activations_and_answers.csv)",
        "- [통과 후보 bank JSON](../results/cognitive_traps_paired_contrast_20261105/qualified_candidate_banks.json)",
        "- [모델·유형별 자료 지원 수](../results/cognitive_traps_paired_contrast_20261105/cohort_support.csv)",
        "- [검색 전 고정 계획](../results/cognitive_traps_paired_contrast_20261105/frozen_plan.json)",
        "- [전체 결과·재현 코드 ZIP](../results/cognitive_traps_paired_contrast_20261105.zip)",
        "", "ZIP에는 새 결과·선정 활성값·분석 코드와 기존 메타데이터·행동 판정 입력을 넣었다. 전체320개 SAE의 재검색에는 기존 type-feature 연구의 anchors.npz 원시 자료가 추가로 필요하며,17GB 원시 ZIP을 이 묶음에 중복 포함하지 않았다. 모델·SAE 가중치도 포함하지 않는다.",
    ]
    note = ROOT / "docs/cognitive_traps_paired_contrast_2026_11_05.md"
    note.write_text("\n".join(lines)+"\n", encoding="utf-8")
    # Presentation-only callout; statistics, ranking and frozen files unchanged.
    report = OUT / "report.html"
    page = report.read_text(encoding="utf-8")
    marker = '<h1>대조군 − 함정: 새로운 SAE 후보 검색</h1>'
    callout = '<p style="background:#fff2d6;padding:14px"><b>해석:</b> 통과11개 모두 평가용12상황에서 대조군 활성이 더 컸다. 그러나 이 유형에는 원본 확정TSP가 없어 함정 회피와의 관련성은 확인되지 않았다. 함정·대조 모두 정답인 쌍에서도 같은 차이가 나타난다. 문장 형식의 차이일 가능성을 배제하지 못한다.</p>'
    assert page.count(marker) == 1
    report.write_text(page.replace(marker, marker+callout), encoding="utf-8")
    write(OUT / "independent_audit.json", {"status":"PASS", "candidate_readouts_recounted":len(recomputed), "paired_rows":len(pairs), "all_320_checkpoints_times_12_types":len(scans), "fit_first_rank_and_distinct_layers_recounted":len(keys), "qualified_namespace_overlap_with_old_final_132":overlap, "qualified_with_original_TSP_support":0, "selection_sha256":sha(OUT/'feature_selection_frozen.json')})
    write(OUT / "local_environment.json", {"python":sys.version, "numpy":np.__version__, "platform":platform.platform(), "execution":"CPU local reanalysis, no new model inference", "source":sha(ROOT/'scripts/cognitive_traps_paired_contrast_20261105.py')})
    package = ROOT / "results/cognitive_traps_paired_contrast_20261105.zip"
    if package.exists():
        raise FileExistsError("Sealed package exists")
    members = {p.relative_to(OUT).as_posix():p for p in OUT.rglob('*') if p.is_file()}
    members.update({"source/scripts/cognitive_traps_paired_contrast_20261105.py":ROOT/'scripts/cognitive_traps_paired_contrast_20261105.py',
                    "source/scripts/finalize_cognitive_traps_paired_contrast_20261105.py":Path(__file__),
                    "source/tests/test_cognitive_traps_paired_contrast_20261105.py":ROOT/'tests/test_cognitive_traps_paired_contrast_20261105.py',
                    "inputs/core360_all_worlds.csv":ROOT/'results/cognitive_traps_tsp_steering_20261104/report/core360_all_worlds.csv',
                    "inputs/previous_type_features.json":old_path,
                    "notes.md":note})
    for model in model_order:
        members[f'inputs/{model}/capture_metadata.json'] = ROOT/'results/cognitive_traps_type_features_20261103/runs'/model/'capture_metadata.json'
    members['inputs/sae_completed.json'] = ROOT/'results/cognitive_traps_type_features_20261103/sae_completed.json'
    members['inputs/raw_archive_receipt.json'] = ROOT/'results/cognitive_traps_type_features_20261103/raw_archive_receipt.json'
    manifest = {n:{"sha256":sha(p),"bytes":p.stat().st_size} for n,p in members.items()}
    with zipfile.ZipFile(package, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name,p in members.items():
            z.write(p,name)
        z.writestr('MANIFEST.json',json.dumps(manifest,ensure_ascii=False,indent=2))
    with zipfile.ZipFile(package) as z:
        for name,record in manifest.items():
            assert hashlib.sha256(z.read(name)).hexdigest() == record['sha256']
    write(OUT/'delivery_manifest.json', {"status":"complete", "zip":str(package), "sha256":sha(package), "bytes":package.stat().st_size, "members_verified":len(manifest), "qualified":len(qualified), "new_gpu_allocations":0, "notes":str(note)})
    print(json.dumps(load(OUT/'delivery_manifest.json'),ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
