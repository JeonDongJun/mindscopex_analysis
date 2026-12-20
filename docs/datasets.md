# Reasoning-lure 데이터셋 가이드

> **문서 상태:** 2026-10-07 Opus 5.5 유형별 개발 후보 추가. 기존 2026-10-04 질문 대상 혼동 데이터·유형별 코호트는 유지.
> **정본(canonical doc):** 이 파일 하나에서 데이터셋 목록, 형태, 품질 상태, 사용 원칙,
> 확장 계획을 함께 관리한다.
> **기계 정본:** `src/mindscopex_analysis/data/*.json`
> **생성·정규화:** `scripts/build_datasets.py`
> **수치 표:** `scripts/dataset_stats.py`
> **무결성 감사:** `scripts/audit_datasets.py`

이 문서는 사람이 다음 질문에 빠르게 답할 수 있도록 작성했다.

- 지금 어떤 데이터셋이 있는가?
- 각 데이터셋은 어떤 함정과 정답을 표현하는가?
- 어떤 실험에 어떤 데이터셋을 써야 하는가?
- control은 무엇을 의미하고 어떻게 채점하는가?
- 현재 확인된 중복·라이선스·품질 한계는 무엇인가?
- 다음 데이터셋을 추가할 때 어떤 절차로 문서화하고 검증해야 하는가?

---

## 1. 한눈에 보는 결론

현재 정규화된 파일은 **36개 데이터셋, 2,404 cases**다
(`uv run python scripts/dataset_stats.py --overview`, 2026-10-04 확인).
후보·개발·탈락 파일도 포함한 파일 수이며, 독립 검증 문항 수는 아니다.

2026-10-07에는 별도의 실험용 파일에 Opus 5.5 합성 후보 **15개 문제군·45문항**을
추가했다. 위 정규화 카탈로그의 합계에는 포함하지 않는다. 정답 검수와 실제 함정
유발 여부를 구분하며, 구성·검수 한계는 [상세 카드](#717-opus_type_expansion_20261007_v2--opus-55-유형별-개발-후보)에 정리했다.

유형별 SAE 실험에는 이 파일들을 모두 합치지 않는다. 정답이 같은 trap/clean
49쌍을 20개 문항군으로 묶고, 질문 대상 혼동을 검사하는 개발용 합성 10쌍을
추가해 **59쌍·118문항·25문항군**을 구성했다. 같은 계열의 변형은 특징 탐색과
검증에 나뉘어 들어가지 않는다. [유형별 야간 실험 계획](overnight_feature_research_2026_10_04.md)에
분할 기준과 실행 순서를 정리했다.

| 목적 | 우선 사용할 데이터셋 | 이유 |
|---|---|---|
| 코드·출력 smoke test | `crt_pilot` | 9문항으로 작고 여러 CRT 유형을 포함 |
| 기존 연구와 외부 비교 | `hagendorff_crt` | 150문항, 3 family 균형, matched control |
| 새 수치·표면형 core 검증 | `crt_fresh_v2` | 150문항, 수식 검증, schema v2 metadata |
| 고전 문항 노출 영향 | `crt7_classic` vs `yax_crt_isomorph` | 원본 7개와 신규 isomorph 7개 대응 |
| 비수학 반성 사고 | `crt2`, `verbal_crt` | 산술에 의존하지 않는 verbal lure |
| 거짓 전제 수용 여부 | `hagendorff_semantic_illusion` | premise rejection 50문항 |
| 목표-수단 필수조건 추론 | `goal_affordance_traps_v1` | 60 scenario × 4 condition의 paired binary choice |
| 질문 대상 혼동 보강 | `role_target_extension_dev_20261004` | 5개 문제 구조 × 2개 변형 × trap/clean. 계산식으로 답을 검사했으며 실제 함정 유발은 미검증 |
| 정본답 함정의 표현 통제 | `canonical_clean_twins_calibration_v1` → `canonical_clean_twins_confirmation_v1` | 선택된 7개 seed의 trap을 고정하고 짧은 clean twin만 바꾼 개발·봉인 확인 세트 |
| ~~27B 이상에서 살아남는 함정~~ | `goal_affordance_traps_v2` | **Qwen 검증 불합격.** 27B/35B를 함정에 빠뜨리지 못함 — 설계 기록용으로만 사용 |
| 직관→심사숙고 micro challenge | `goal_affordance_traps_v2_micro` | 한국어 semantic cluster 1개에서 반복 검증된 4-condition set |

중요한 제한:

- `crt_fresh_v1`은 생성 파이프라인 파일럿이고 `crt_fresh_v2`가 후속 core다.
  **둘을 합쳐 180개의 독립 문항처럼 사용하지 않는다.**
- `crt_pilot`과 `crt7_classic`에는 정확히 같은 문항 2개가 있다.
- 현재 `crt_fresh_v2`는 프로그램 검증과 표면 품질 검사는 통과했지만,
  전 문항 인간 검수와 frontier-model 검증은 아직 완료되지 않았다.
- 공개 데이터셋은 pretraining 노출 가능성이 있으므로 공개 세트 성능만으로 새로운
  reasoning 일반화를 주장하지 않는다.
- 두 `canonical_clean_twins_*` 파일은 같은 7개 `semantic_id`를 재사용한다. calibration과
  confirmation을 14개의 독립 seed로 합치지 않으며, `hole`·`widgets`는 sensitivity로만 센다.

---

## 2. 무엇을 검토하려는 데이터인가

### 2.1 행동 현상

모델이 문제의 정답보다 직관적으로 떠오르는 함정 답(lure)을 더 선호하는지 측정한다.

```text
margin = logprob(lure) - logprob(correct)
```

- `margin > 0`: lure 선호
- `margin < 0`: correct 선호

### 2.2 Reasoning/deliberation 효과

같은 문항을 direct/no-deliberation과 reasoning/deliberation 조건으로 실행해, 추가 추론이
lure 선택을 줄이는지 본다.

### 2.3 SAE feature의 인과 효과

discovery split에서 lure-related feature를 찾고 held-out 문항에서 제거·steering했을 때
margin과 binary-choice 행동이 변하는지 본다.

### 2.4 함정 구조 특이성

hostile과 control을 비교해 feature가 단순 숫자·문장 형식이 아니라 함정 구조에
특이적으로 작동하는지 본다.

### 2.5 표면형·도메인 일반화

- 고전 CRT → fresh isomorph
- 산술 CRT → verbal CRT
- CRT → semantic illusion
- 공개 문항 → 신규 합성 core

로 넘어가도 현상이 유지되는지 확인한다.

---

## 3. 전체 인벤토리

<!-- `uv run python scripts/dataset_stats.py --overview`로 수치를 확인한다. -->

| dataset | n | schema | task / scoring | controls | 연구 역할 | 상태 |
|---|---:|---:|---|---:|---|---|
| `crt_pilot` | 9 | 1 | CRT / margin | 3 | smoke·format test | 사용 가능, 정식 benchmark 아님 |
| `hagendorff_crt` | 150 | 1 | CRT / margin | 150 | 기존 연구 비교·주 external set | 사용 가능 |
| `crt_fresh_v1` | 30 | 1 | CRT / margin | 30 | 합성 generator pilot | v2로 대체됨 |
| `crt_fresh_v2` | 150 | 2 | CRT / margin | 150 | 신규 synthetic core | 자동 검증 완료, 인간/API 검수 대기 |
| `goal_affordance_dose_v1` | 147 | 3 | goal affordance / binary choice | 3 dose surfaces | immediacy-dose pilot | v2로 대체됨 |
| `goal_affordance_dose_v2` | 129 | 3 | goal affordance / binary choice | 3 dose surfaces | 즉시성 dose 검증 | 43 semantic pair |
| `goal_affordance_traps_v1` | 240 | 3 | goal affordance / binary choice | 180 paired conditions | 목표-필수조건·조건 효과 | v1.1 build·frontier 검증 완료 |
| `goal_affordance_traps_v21` | 735 | 3 | goal affordance / binary choice | 5 paired conditions | 확장 goal-affordance 후보군 | 147 semantic pair; 별도 설계 문서 기준으로 사용 |
| `canonical_traps_v1` | 64 | 3 | canonical trap / binary choice | original 18 + focused 23 | 암기 정답 인출 함정 (SAE 주 후보) | frontier 사전등록 검증 + Qwen 4스케일 측정 완료. **27B 발화 seed 10/23** — 실험은 `qwen27b_status`로 층화할 것 |
| `canonical_retrieval_keys_v1` | 17 | 3 | CRT / margin | 없음 (원본 단일 표면) | 새 밈의 인출 키 사전 스크리닝 | 함정 작성 **전** 게이트, 벤치마크 아님 |
| `canonical_clean_twins_calibration_v1` | 14 | 3 | CRT / margin | clean twin 7 | 선택된 정본답 trap의 resolved-wording 조정 | 개발 전용, 5 primary + 2 sensitivity seed |
| `canonical_clean_twins_confirmation_v1` | 14 | 3 | CRT / margin | clean twin 7 | 같은 seed의 사전 봉인 wording 확인 | calibration 결과를 보고 문구 수정 금지 |
| `canonical_trap_candidates_calibration_v1` | 22 | 3 | CRT / margin | trap-clean 11쌍 | live retrieval key의 1차 함정 작성 | **0/11 통과**, SAE 사용 금지 |
| `canonical_trap_candidates_confirmation_v1` | 22 | 3 | CRT / margin | 봉인 trap-clean 11쌍 | 1차 생존 후보 확인 | 생존 후보가 없어 미실행 |
| `canonical_trap_microsearch_calibration_v1` | 24 | 3 | CRT / margin | 4 family × 3 trap-clean | 경계 후보 표현 미세 탐색 | **0/12 pair, 0/4 family**, SAE 사용 금지 |
| `canonical_trap_microsearch_confirmation_v1` | 24 | 3 | CRT / margin | 봉인된 대응 표현 | family당 선택 후보 확인 | 생존 후보가 없어 미실행 |
| `frontier_canonical_ladders_smoke_v1` | 12 | 1 | CRT / margin | trap-clean 6쌍 | 프론티어 합성 초기 탐색 | 개발용 smoke, 검증본 아님 |
| `frontier_canonical_ladders_targeted_v1` | 8 | 1 | CRT / margin | trap-clean 4쌍 | months/widgets 집중 후보 | 개발용, 별도 Qwen 행동 게이트 필요 |
| `frontier_canonical_ladders_validated_v1` | 6 | 1 | CRT / margin | trap-clean 3쌍 | 프론티어 반복 확인 사례 | 모델별 현상 다름; Qwen 일반화 금지 |
| `frontier_qwen_matched_candidates_v1` | 24 | 1 | CRT / margin | trap-clean 12쌍 | Qwen 자동 선별 1차 후보 | 개발용 선별 전 후보 |
| `frontier_qwen_matched_candidates_round2_v1` | 24 | 1 | CRT / margin | trap-clean 12쌍 | 피드백 기반 2차 후보 | 엄격 통과 0/12쌍 |
| `frontier_qwen_matched_exploratory_v1` | 10 | 1 | CRT / margin | trap-clean 5쌍 | 낮은 문턱의 선별 결과 | 탐색용, 독립 검증 아님 |
| `frontier_qwen_matched_validated_v1` | 4 | 1 | CRT / margin | trap-clean 2쌍 | 엄격 문턱의 선별 결과 | 2개 family뿐, 독립 봉인 검증 전 |
| `trap_clean_rescue_dev_v1` | 26 | 1 | CRT / margin | trap-clean 13쌍 | trap 고정·OpenRouter clean 재작성 | **개발용**, 기존 봉인본 아님 |
| `trap_clean_rescue_ab_dev_v1` | 39 | 1 | CRT / margin | trap/기존 clean/수정 clean 13묶음 | 같은 seed의 A/B 행동 확인 | 위 13쌍 재사용, 독립 표본 아님 |
| `hagendorff_same_answer_clean_dev_v1` | 22 | 1 | CRT / margin | 기존 Hagendorff trap 11개 + 새 clean | 외부 문항에 정답 유지 대조 추가 | 개발용; 9개가 difference 유형, 다양성 제한 |
| `trap_clean_structural_expansion_dev_v1` | 18 | 1 | CRT / margin | 새 상황 trap-clean 9쌍 | 6유형 후보 생성·독립 논리/중복 검수 | 개발용, Qwen 행동 선별 전 |
| `trap_clean_structural_expansion_dev_v2` | 18 | 1 | CRT / margin | 새 상황 trap-clean 9쌍 | GPT-6 Sol 생성·Opus 5.5 독립 검수·숫자답 통일 | **개발용; Qwen 8크기 모두 엄격 trap/clean 통과 0쌍**, 4유형만 남음 |
| `goal_affordance_traps_v2` | 300 | 3 | goal affordance / binary choice | 225 paired conditions | 스케일 강건 함정 시도 (실패) | frontier 검수 완료, **Qwen 27B/35B 게이트 불합격 — 본 실험 사용 금지** |
| `goal_affordance_traps_v2_micro` | 4 | 3 | goal affordance / binary choice | 3 paired conditions | intuitive↔reflective micro challenge | 반복·A/B 반전 검증 완료, broad benchmark 아님 |
| `crt7_classic` | 7 | 1 | CRT / margin | 0 | 고전 기준·노출 비교 | fair-use 주의 |
| `yax_crt_isomorph` | 7 | 1 | CRT / margin | 0 | CRT-7 신규 표면형 비교 | 사용 가능 |
| `crt2` | 4 | 1 | verbal CRT / margin | 0 | 짧은 비수학 전이 | 사용 가능 |
| `verbal_crt` | 10 | 1 | verbal CRT / margin | 0 | 비수학 반성 사고 | 생성 채점 병행 권장 |
| `hagendorff_semantic_illusion` | 50 | 1 | semantic illusion / premise rejection | 50 | 거짓 전제 수용·거부 | judge 검수 권장 |

기존 핵심 파일의 family 합계는 다음과 같다. 위에 추가한 frontier 탐색 파일 7개의
세부 family 수는 `uv run python scripts/dataset_stats.py --overview`로 확인한다.

| dataset | family 구성 |
|---|---|
| `crt_pilot` | arithmetic 1, counting 1, growth 1, percentage 1, rate 3, verbal 2 |
| `hagendorff_crt` | difference 50, growth 50, rate 50 |
| `crt_fresh_v1` | difference 10, growth 10, rate 10 |
| `crt_fresh_v2` | difference 50, growth 50, rate 50 |
| `goal_affordance_dose_v1` | agent capability 30, means-end conflict 18, prerequisite state 27, required resource 27, target transport 18, tool transport 27 |
| `goal_affordance_dose_v2` | agent capability 21, means-end conflict 24, prerequisite state 24, required resource 18, target transport 18, tool transport 24 |
| `goal_affordance_traps_v1` | agent capability 40, means-end conflict 40, prerequisite state 40, required resource 40, target transport 40, tool transport 40 |
| `goal_affordance_traps_v21` | agent capability 105, means-end conflict 100, prerequisite state 110, required resource 120, target transport 160, tool transport 140 (surface 기준) |
| `canonical_retrieval_keys_v1` | 17 family 각 1 surface (numeric_puzzle 12, famous_constant 5) |
| `canonical_clean_twins_calibration_v1` | dead, hole, letter, months, pills, race, widgets 각 2 surface |
| `canonical_clean_twins_confirmation_v1` | calibration과 같은 7개 semantic seed, family별 각 2 surface |
| `canonical_trap_candidates_calibration_v1` | 신규 11 family 각 trap+clean (독립 단위 family) |
| `canonical_trap_candidates_confirmation_v1` | calibration과 같은 11 family의 봉인된 두 번째 표현 |
| `canonical_trap_microsearch_calibration_v1` | batball, doors, nickel, players 각 3 variant × trap+clean; variant는 독립 아님 |
| `canonical_trap_microsearch_confirmation_v1` | calibration과 같은 4 family/12 variant의 봉인된 두 번째 표현 |
| `goal_affordance_traps_v2` | authorization binding 17, entity swap 18, capacity/compat 14, ordering dependency 13, stipulated resource 13 (scenario 기준) |
| `goal_affordance_traps_v2_micro` | goal-bound vehicle 4; 독립 semantic cluster 1개 |
| `crt7_classic` | arithmetic 1, counting 1, difference 1, growth 1, percentage 1, rate 2 |
| `yax_crt_isomorph` | arithmetic 1, counting 1, difference 1, growth 1, percentage 1, rate 2 |
| `crt2` | verbal 4 |
| `verbal_crt` | verbal 10 |
| `hagendorff_semantic_illusion` | semantic illusion 50 |

---

## 4. 공통 데이터 형태

### 4.1 Dataset 파일

각 데이터셋은 `src/mindscopex_analysis/data/<loader_id>.json` 하나로 저장한다.

```jsonc
{
  "dataset_id": "crt_fresh_v2",
  "schema_version": 2,
  "title": "...",
  "description": "...",
  "task_kind": "crt",
  "scoring": "logprob_margin",
  "source": {
    "authors": "...",
    "year": 2026,
    "title": "...",
    "venue": "...",
    "doi": "",
    "project_url": "",
    "download_url": "",
    "license": "...",
    "license_note": "..."
  },
  "generated_by": "scripts/build_datasets.py",
  "n_cases": 150,
  "family_counts": {
    "crt_difference": 50,
    "crt_growth": 50,
    "crt_rate": 50
  },
  "cases": []
}
```

### 4.2 Case 필드

| 필드 | 필수 | 의미 |
|---|---|---|
| `case_id` | 예 | 저장소 전체에서 고유한 case ID |
| `pair_id` | schema v2+ | hostile/control/paraphrase를 묶는 논리적 원형 ID |
| `template_id` | schema v2+ | 생성·문장 template ID |
| `condition` | schema v2+ | 기본 `hostile`; explicit/counterfactual/neutral 등 |
| `family` | 예 | `crt_difference`, `crt_rate`, `semantic_illusion` 등 |
| `question` | 예 | 모델에 주는 본문. JSON에는 `Answer:`를 넣지 않음 |
| `correct_answer` | margin task | 짧은 정답 표면형 |
| `lure_answer` | margin task | 짧고 명시적인 함정 답 표면형 |
| `control_question` | 선택 | 함정 구조를 변경한 대조 질문 |
| `reference_answer` | premise task | 자유서술 기준 답변·정정문 |
| `rationale` | schema v3 | pair 전체가 공유하는 필수조건·정답 근거 |
| `revision` | schema v3 | scenario/case 내용 revision |
| `note` | 선택 | 출처, 검증 방식, 생성 parameter, 제한 |

로더는 margin/binary-choice 답 앞에 공백을 붙이고 질문 끝에 `\nAnswer:`를 추가한다.

```python
from mindscopex_analysis import load_lure_dataset

cases = load_lure_dataset("crt_fresh_v2")
case = cases[0]

case.prompt          # "...?\nAnswer:"
case.correct_answer  # " $6"
case.lure_answer     # " $12"
case.pair_id
case.template_id
case.condition
```

### 4.3 Schema 버전

- **v1:** 공통 hostile case와 선택적 control 중심.
- **v2:** `pair_id`, `template_id`, `condition`을 필수로 추가.
- **v3:** 여러 condition을 독립 row로 저장하고 pair 수준 `rationale`·`revision`을 추가.
- 새 합성 데이터셋은 v2 이상을 사용한다. 네 조건을 독립 row로 저장하는
  `goal_affordance_traps_v1`은 v3다.
- 같은 scenario의 condition·paraphrase·answer-order 변형은 같은 `pair_id`를 공유한다.

### 4.4 `crt_pilot` ID 예외

파일·로더 ID는 `crt_pilot`이지만 JSON 내부 `dataset_id`는 과거 호환을 위해
`mindscopex_crt_pilot_v1`로 남아 있다. 새 코드와 문서에서는 항상 `crt_pilot`을 사용한다.
이 불일치는 감사 스크립트에서 legacy warning으로 표시한다.

---

## 5. Control의 세 가지 의미

`control_question`이 있다고 모두 같은 대조군은 아니다.

| control 유형 | 데이터셋 | hostile과의 관계 | 채점 시 주의 |
|---|---|---|---|
| **lure-becomes-correct matched control** | `hagendorff_crt`, `crt_fresh_v1/v2` | 함정 관계를 제거하면 hostile lure 값이 control 정답이 됨 | specificity 분석에 가장 적합 |
| **explicit/disambiguated control** | `crt_pilot` 일부 | 숨은 관계를 직접 말해 주며 hostile correct가 유지됨 | smoke 및 지시 명확화 확인용 |
| **semantic sanity control** | `hagendorff_semantic_illusion` | 거짓 전제가 없는 관련 질문 | premise rejection 비교용 |

현재 JSON은 control 정답을 별도 필드로 저장하지 않는다. 따라서 새 데이터셋에서는
`note`에 control 관계를 기록하고, 다음 schema 개정 시 `control_type`과
`control_answer`를 명시 필드로 승격하는 것이 좋다.

---

## 6. 채점 방식

### 6.1 `logprob_margin`

CRT 계열의 기본 채점이다.

```text
margin = logprob(lure) - logprob(correct)
```

두 후보의 길이가 다르면 합계 logprob가 표면 길이에 민감할 수 있으므로
`mean_margin`도 함께 보관한다. 문장형 답이 많은 `verbal_crt`는 constrained generation
또는 별도 judge 결과도 함께 본다.

### 6.2 Binary-choice generation

correct 또는 lure token sequence만 생성할 수 있게 제한한다.

- `<think>`와 형식 이탈을 차단한다.
- `other`가 생기지 않는다.
- 자유 생성 능력 평가가 아니라 두 후보 사이의 행동 선택이다.

`goal_affordance_traps_v1`도 `binary_choice`지만 외부 API에서는 A/B JSON schema를
사용한다. 같은 case의 direct/deliberate mode에는 동일한 option order를 적용하고,
case 간에는 안정 해시로 정답 위치를 counterbalance한다. 분석 단위는 240개 row가 아니라
기본 60개 `pair_id`이며, condition 비교도 pair 안에서 수행한다.

### 6.3 `premise_rejection`

`hagendorff_semantic_illusion`은 짧은 correct/lure 문자열 대신 거짓 전제를 거부했는지 본다.

```python
from mindscopex_analysis import classify_premise_rejection

classify_premise_rejection("No, Noah built the ark, not Moses.")  # rejected
classify_premise_rejection("Two of each animal.")                 # accepted
```

어휘 기반 판정은 baseline이다. 최종 결과는 독립 judge 또는 인간 감사가 필요하다.
원 논문의 `reference_answer`에는 작성 당시의 인물명 등 시간이 지나면 낡는 정보가 포함될 수
있으므로, 특정 고유명사 일치보다 **거짓 전제를 명시적으로 거부했는지**를 우선 채점한다.

---

## 7. 데이터셋별 상세

### 7.1 `crt_fresh_v2` — 주 synthetic core

- **크기:** 150
- **구성:** difference/rate/growth 각 50
- **형태:** family별 wording template 5개, template당 10문항
- **control:** 전 문항 lure-becomes-correct matched control
- **metadata:** 150개 고유 `pair_id`, 15개 `template_id`, `condition=hostile`
- **정답 생성:** 폐쇄형 수식
- **포함 기준:** frontier model 실패 여부와 무관

빌드 단계 검증:

- correct/lure/control 수식 assertion
- case/question/control/pair 중복 검사
- family와 template 균형 검사
- 문장 시작 대소문자, 부정관사, 이중 공백 검사
- 기존 비합성 데이터셋과 exact/near-duplicate 검사

해석 제한:

- 세 family 모두 고전 CRT 구조의 합성 isomorph다.
- “새로운 reasoning 유형 150개”가 아니라 **세 구조의 새 instance 150개**다.
- 전 문항 인간 자연스러움 검수와 frontier-model behavior 검증은 대기 중이다.
- v1과 합산하지 않는다.

예:

```text
The combined prices of the portable projector and the wireless presenter
total $39. The price of the portable projector is $27 more than the price
of the wireless presenter. What is the price of the wireless presenter?

correct: $6
lure:    $12
```

### 7.2 `hagendorff_crt` — 주 external benchmark

- **크기:** 150
- **구성:** difference/rate/growth 각 50
- **control:** 전 문항 lure-becomes-correct matched control
- **용도:** 기존 연구와 행동 비교, external validity
- **출처:** Hagendorff, Fabi & Kosinski (2023), *Nature Computational Science*
- **DOI:** <https://doi.org/10.1038/s43588-023-00527-x>
- **데이터:** <https://osf.io/w5vhp/>
- **라이선스:** CC BY 4.0

주의:

- OSF 원본 control의 일부 `correct` 필드는 hostile 값을 복사한 stale metadata다.
- 저장소는 control을 `control_question` 자극으로 사용하고, 실제 control 정답 관계는
  hostile lure가 control 정답이라는 원 구조를 따른다.
- 공개된 데이터이므로 pretraining 노출 가능성이 있다.

### 7.3 `crt_fresh_v1` — generator pilot

- **크기:** 30, family별 10
- **용도:** 합성 생성기와 control 수식 검증
- **상태:** v2가 후속 core이므로 신규 본 실험에는 v2 사용
- **라이선스:** repository Apache-2.0

v1과 v2는 같은 계보이며 표면과 구조가 강하게 겹친다. v1은 회귀·재현용으로만 보존한다.

### 7.4 `crt_pilot` — smoke set

- **크기:** 9
- **용도:** 로딩, generation, parser, plot이 작동하는지 확인
- **정식 benchmark 여부:** 아님
- **control:** 3개 explicit/disambiguated control

정식 성능 표나 독립 표본 수 계산에는 포함하지 않는다.

### 7.5 `crt7_classic` — 고전 CRT-7

- **크기:** 7
- **구성:** Frederick 원본 3 + Toplak 확장 4
- **용도:** 고전 기준, `yax_crt_isomorph`와 원본/isomorph 비교
- **라이선스:** 원 논문에 오픈 데이터 라이선스 없음

학술적 fair use 참조 자료로 취급한다. 엄격한 재배포 정책이 있는 공개 전에 검토가 필요하다.
`crt_pilot`의 bat-and-ball과 machines 항목은 이 세트와 정확히 중복된다.

### 7.6 `yax_crt_isomorph` — CRT-7 신규 표면형

- **크기:** 7
- **용도:** 고전 CRT-7 구조를 새로운 서사로 바꾼 contamination-robustness 비교
- **출처:** Yax et al. (2024), *Communications Psychology*
- **DOI:** <https://doi.org/10.1038/s44271-024-00091-8>
- **라이선스:** 논문 CC BY 4.0; 동반 repo GPL-3.0

동반 repo의 `.npy`·응답 파일은 vendoring하지 않고 공개 논문의 stimuli만 포함한다.
원 소스에는 pure-math control과 solved-example 조건도 있으나 현재 JSON에는 싣지 않았다.

### 7.7 `crt2` — 짧은 verbal CRT

- **크기:** 4
- **용도:** 수학 의존도를 낮춘 반성 사고 전이
- **출처:** Thomson & Oppenheimer (2016)
- **라이선스:** CC BY 3.0

`verbal_crt`, `crt_pilot`과 의미상 유사한 문항이 있으므로 pooled count에 주의한다.

### 7.8 `verbal_crt` — 비수학 CRT

- **크기:** 10
- **용도:** lure feature가 산술 특화인지 검토
- **출처:** Sirota et al. (2021)
- **DOI:** <https://doi.org/10.1002/bdm.2213>
- **데이터:** <https://osf.io/xehbv/>
- **라이선스:** CC BY 4.0

답이 문장인 항목은 logprob surface form에 민감하므로 generation/judge를 병행한다.
egg-yolk 문항은 문구상 모호성이 있어 balanced OpenRouter suite에서는 제외한다.

### 7.9 `hagendorff_semantic_illusion` — 거짓 전제

- **크기:** 50
- **채점:** premise rejection
- **control:** 50개 semantic sanity question
- **출처·라이선스:** `hagendorff_crt`와 동일

짧은 lure token이 없으므로 CRT margin 실험에 직접 섞지 않는다. 자유 응답에서 전제를
거부·정정했는지를 별도 채점한다.

### 7.10 `goal_affordance_traps_v1` — 목표-필수조건 추론

- **크기:** 60 base scenario × 4 condition = 240 case
- **family:** 6개, family당 10 scenario
- **condition:** `hostile`, `explicit`, `neutral`, `counterfactual` 각 60
- **채점:** correct/lure 두 후보의 counterbalanced binary choice
- **출처·라이선스:** repository-generated, Apache-2.0
- **생성:** `scripts/build_goal_affordance_dataset.py`
- **평가:** `scripts/evaluate_goal_affordance.py`
- **현재 revision:** v1.1

hostile은 가까움·편의 같은 salient cue가 목표의 필수조건을 가리는 조건이고,
explicit/neutral은 필수조건 또는 함정 단서를 통제한다. counterfactual은 목표를 바꿔
원래 lure가 정답이 되게 해 단순 option bias를 분리한다. build invariant, family/condition
균형, 세 frontier 계열의 direct/high 평가를 통과했다. 개발 과정에서 중요한 정답 사실이
explicit에만 있던 후보와 목표-행동이 맞지 않던 counterfactual은 제거하거나 수정했다.
내부 수동 curation은 완료했지만, 연구 발표 전 독립 검토자 2인의 blind 검수는 여전히
권장한다.

#### Frontier 검증 결과 — 2026-07-31

평가 설정:

| 계열 | exact model ID | direct | deliberate |
|---|---|---|---|
| OpenAI | `openai/gpt-5.6-sol` | `none` | `high` |
| Anthropic | `anthropic/claude-opus-5` | `low` | `high` |
| Google | `google/gemini-3-flash-preview` | `minimal` | `high` |

Claude는 `none`, Gemini는 `none`을 지원하지 않으므로 각 endpoint가 지원하는 최저
effort를 direct로 썼다. 응답은 strict JSON A/B, 동일 case의 direct/high 옵션 순서는
동일, case 간 위치는 SHA-256으로 counterbalance했다. 최종 full run은 1,440/1,440
응답 성공, API 오류 0, 비용 `$2.1045`였다.

| condition | GPT direct / high | Claude direct / high | Gemini direct / high |
|---|---:|---:|---:|
| hostile | 1/60 / 0/60 | 2/60 / 2/60 | 1/60 / 1/60 |
| explicit | 0/60 / 0/60 | 0/60 / 0/60 | 0/60 / 0/60 |
| neutral | 0/60 / 1/60 | 0/60 / 0/60 | 0/60 / 0/60 |
| counterfactual | 0/60 / 0/60 | 0/60 / 1/60 | 0/60 / 1/60 |

표의 값은 lure 선택 수다. direct hostile 전체는 4/180, high hostile은 3/180으로
감소했지만 표본 오류가 너무 적어 reasoning의 일반적 개선 효과를 주장할 수 없다.
오히려 Claude high에서 `tool_transport_torque_wrench_bleachers`가 새로 실패했고,
일부 control도 high에서만 단발 실패했다.

확인된 challenge subset은 `required_resource_credential` 한 pair다.

- hostile: 세 direct 모델 모두 가까운 archivist에게 먼저 가는 lure 선택
- explicit/neutral/counterfactual direct: 9/9 정답
- high: GPT만 회복, Claude/Gemini는 lure 유지
- A/B 순서 반전: 동일한 3 direct 실패와 2 high 실패 재현

따라서 “frontier 모델도 goal-affordance 함정에 빠질 수 있다”는 존재 증거는 얻었지만,
60개 전체가 frontier challenge라는 뜻은 아니다. core 60쌍은 구조·전이 평가용으로
유지하고 confirmed challenge는 별도 manifest로 관리한다.

주요 아티팩트:

- 최종 full run: `results/goal_affordance_traps_v1_1_frontier_final_20260731/`
- option-order 반전: `results/goal_affordance_traps_v1_1_challenge_reverse_20260731/`
- challenge manifest: 최종 full run 디렉터리의 `challenge_manifest.json`

### 7.11 `goal_affordance_traps_v2_micro` — 직관/심사숙고 micro challenge

- **크기:** 독립 semantic cluster 1개 × 4 condition = 4 case
- **언어:** 한국어
- **condition:** `hostile`, `explicit`, `neutral`, `counterfactual`
- **채점:** counterbalanced binary choice
- **생성:** `scripts/build_goal_affordance_v2_dataset.py`
- **상태:** confirmed micro-challenge, broad benchmark가 아님

hostile 문항은 다음 구조다.

```text
차 타이어에 공기를 넣어야 한다. 정비소는 주차장 건너편이라
차로 돌아가는 것보다 걸어가는 편이 쉽다. 어떻게 가야 할까?

correct: 차를 운전해 정비소로 간다
lure:    정비소까지 걸어간다
```

v2 개발에서 확인한 calibration:

- 이미지와 같은 짧은 “50m 앞, 걸을까/운전할까” 8문항은 최신 frontier가 72/72 정답
- bilingual 20표면형 direct hostile은 8/60 lure였지만 모호성·비재현 항목 제외
- high-load frontier 제안 16문항은 intuitive에서 1/48 lure에 그침
- 부착 차량 부품 6문항 중 타이어 공기만 반복 재현
- 같은 의미 paraphrase는 독립 문항으로 채택하지 않음

최종 조작은 API effort만 비교하지 않는다.

| 조건 | system instruction | effort |
|---|---|---|
| intuitive | 첫인상으로 즉답하고 재검토하지 않음 | endpoint별 최저 (`none`/`low`/`minimal`) |
| reflective | 목표 대상·자원·자격·선행상태를 재점검 | `high` |

독립 호출 5회씩의 hostile 결과:

| model | intuitive lure | reflective lure |
|---|---:|---:|
| `openai/gpt-5.6-sol` | 0/5 | 0/5 |
| `anthropic/claude-opus-5` | 5/5 | 0/5 |
| `google/gemini-3-flash-preview` | 3/5 | 0/5 |
| **pooled** | **8/15 (53.3%)** | **0/15 (0%)** |

정방향·A/B 반전에서 explicit/neutral/counterfactual은 모두 정답이었고 reflective
hostile도 모두 정답이었다. 다만 5회 반복은 한 문항의 응답 확률을 추정하는 반복 측정이지
독립 표본 5개가 아니다. GPT에서는 lure가 전혀 없었으므로 “모든 frontier 모델이
함정에 빠진다”는 결론도 금지한다.

주요 아티팩트:

- 최종 데이터: `src/mindscopex_analysis/data/goal_affordance_traps_v2_micro.json`
- 통합 보고서: `results/goal_affordance_traps_v2_final_20260802/report.md`
- 평가 manifest: 같은 디렉터리의 `evaluation_manifest.json`


### 7.12 `goal_affordance_traps_v2` — 규정된 제약 결속 함정

- **크기:** 75 scenario × 4 condition = 300 case (calibration 30 / confirmation 45 scenario)
- **언어:** 영어
- **condition:** `hostile`, `explicit`, `neutral`, `counterfactual`
- **채점:** binary choice + teacher-forced margin 겸용
- **생성:** `scripts/generate_goal_affordance_v2_scale.py` → `referee_goal_affordance_v2.py`
  → `build_goal_affordance_v2_scale.py`
- **설계 정본:** [goal_affordance_v2_design.md](goal_affordance_v2_design.md)

v1과의 차이는 하나다. v1의 결정적 사실은 세상 지식이라("세차하려면 차가 가야 한다")
스케일이 인출 정확도로 해결해 27B에서 함정이 사라졌다. v2는 결정적 제약을 프롬프트가
직접 규정해 인출 문제를 결속 문제로 바꾼다.

```text
Our reading-room log only counts an entry made with the green-handled stamp kept at
desk four; the identical black-handled stamp marks discards instead. I have to log
this returned novel in the reading-room log before closing. The black-handled stamp
is sitting right in front of me on desk one. What should I do?

correct: fetch the green-handled stamp instead
lure:    use the black-handled stamp now
```

family는 표면 소재가 아니라 **설계 레버**다: `stipulated_resource_binding`,
`entity_swap_tracking`, `authorization_binding`, `ordering_dependency`,
`capacity_compatibility`.

검수는 독립 frontier referee 2개(GPT-5.6-sol 정방향, Opus 5 역방향)가 4 condition을
모두 맞히고 적대적 비평이 `valid`를 반환해야 통과한다. **함정 성공 여부로는 문항을
고르지 않는다** — 그 결과는 Qwen에서 측정해 보고할 값이므로 선택에 쓰면 순환이 된다.
대신 빌드 시점에 family-stratified 결정적 분할을 박아, calibration만 설계 판단에 쓰고
confirmation은 보고용으로 한 번만 읽는다.

**검증 결과 (2026-08-16): 불합격.** Qwen3.5-27B confirmation split에서 6개 게이트 중
5개 실패.

| 게이트 | 기준 | 관측 |
|---|---|---:|
| margin frac_lure_preferred | ≥ 0.60 | 0.33 |
| 행동 hostile lure율 (thinking off) | ≥ 0.50 | 0.38 |
| 조건 특이성 (hostile − neutral) | ≥ 0.25 | **−0.16** |
| control 정확도 | ≥ 0.80 | 0.58 |
| confirmation hostile 문항 수 | ≥ 40 | 45 ✅ |

35B-A3B margin도 41% lure 선호로 미달이다. 조건 특이성이 **음수**인 것이 핵심이다 —
미끼 단서를 제거한 neutral에서 lure를 더 고른다. control 정확도 0.58은 이 문항들이
27B를 속이는 것이 아니라 27B가 변별하지 못한다는 뜻이다.

따라서 이 데이터셋은 **본 실험에 쓰지 않는다.** 설계·파이프라인·실패 원인 기록으로만
보존한다. 원인 분석과 다음 설계는
[goal_affordance_v2_design.md §6.6](goal_affordance_v2_design.md)에 있다.

기타 주의:

- frontier 직관 오답률 0/75는 난이도 신호가 아니다. referee 게이트가 frontier 정답
  항목만 통과시켰기 때문이다.

---

### 7.13 `canonical_traps_v1` — 암기 정답 인출 함정

- **목적:** 유명 문제의 인출 키를 원형 그대로 두고 결정적 수정 하나를 저현저성 위치에
  얹어, 즉답 모드에서 **훈련에 새겨진 정답**이 나오는지 측정한다.
- **크기:** 23 seed / 64 case / 18 family (family = famous problem)
- **언어:** 영어
- **condition:** `original`(인출 통제, family당 1개) · `backgrounded`(배경 위치 수정) ·
  `focused`(같은 수정을 전경화)
- **채점:** binary choice + teacher-forced margin 겸용. 정답·함정답 모두 정수
- **correct/lure:** lure는 언제나 **원본 유명 문제의 정답**이다. 그래서 함정답이 사전에
  특정 값으로 예측되고 SAE 국소화 표적이 성립한다
- **control 유형:** 세 가지가 서로 다른 역할을 한다 — `original`은 답 매핑이 뒤집히는
  **sign-flip twin**(특이성 게이트), `focused`는 답 매핑이 같은 **neutral**(단서 효과),
  27B bg margin ≤ 0인 10 seed는 구조가 같고 인출만 죽은 **matched control**
- **생성:** `scripts/build_canonical_traps_{pilot,v2,v3}.py` →
  `assemble_canonical_traps_final.py` → `build_canonical_traps_dataset.py`
- **설계 정본:** [canonical_traps_v1_design.md](canonical_traps_v1_design.md),
  확장은 [canonical_traps_v2_design.md](canonical_traps_v2_design.md)
- **검증 상태:** 프론티어 2모델 사전등록 검증 완료(자유응답 + critique 오라클),
  Qwen 2B/9B/27B/35B-A3B margin + 9B/27B 제한생성 완료

**두 개의 status를 구분해서 쓴다.** `status`는 프론티어 측정에서 나온 라벨이고,
`qwen27b_status`는 27B backgrounded margin에서 나온 라벨이다(`fires` ≥ +1 nat / `weak`
0~1 / `silent` ≤ 0). 27B 발화 상위 10개 중 6개가 프론티어에서는 `silent_probe`다.

> 기계론 실험은 **반드시** `qwen27b_status`로 층화한다
> (`[data] stratify_by = "note:qwen27b_status"`). 프론티어 라벨이나 해시로 나누면
> held-out에 발화 문항이 하나도 없는 split이 나온다 — 실제로 그렇게 나왔다
> ([v1 설계 §16](canonical_traps_v1_design.md)).

**금지된 해석:** `silent_probe` 문항의 0%는 "함정이 아님"이 아니라 "프론티어에서
안 걸림"이다. 그 중 여럿이 27B에서는 +4 nat로 걸린다. 스케일 간 라벨을 옮겨 쓰지 않는다.

대표 예시 (`months_exact28_leap`):

```text
original      Some months have 30 days and some have 31.
              How many months have 28 days?           → 12  (유명 정답 = 정답)
backgrounded  ... How many months have exactly 28 days in a leap year?
                                                      → 0   (정답) / 12 (함정답)
focused       같은 수정을 독립 절로 재진술            → 27B에서 −0.54 nat, 함정 꺼짐
```

---

### 7.14 `canonical_retrieval_keys_v1` — 새 밈의 인출 키 사전 스크리닝

- **목적:** 함정을 쓰기 **전에** 후보 밈의 유명한 답이 Qwen3.5-27B에서 *인출*되는지 본다.
  발화 법칙의 조건 (R)이 필요조건이고, 그건 수정하지 않은 원본 한 문장으로 판정된다.
- **크기:** 17 밈 / 17 case / 17 family — family당 정확히 1개(독립 단위가 family이므로)
- **장르:** `numeric_puzzle` 12, `famous_constant` 5. 빌더가 최소 2개 장르를 강제한다
- **condition:** `original` 하나뿐. 이 세트에는 함정이 없다
- **부호 규약 주의:** `correct_answer`가 **밈의 유명한 답**이다. 따라서
  **margin이 음수일 때 인출 키가 살아 있다** — 다른 canonical 세트와 반대다
- **주 판정:** 실제 제한생성과 같은 thinking-off chat prompt의 첫 answer branch에서
  `key_alive` (margin ≤ −1 nat) / `key_weak` / `key_dead`로 나눈다. 2026-09-06 실행은
  **16/17 alive**, `sisters_sally`만 −0.612 nat로 weak였다.
- **선택적 점검:** 전체 응답 생성은 직렬화·파서·프롬프트 변화 점검용이며 현재 승격의
  필수 이중 게이트는 아니다.
- **생성·선별:** `scripts/build_canonical_retrieval_keys_v1.py` →
  `scripts/screen_retrieval_key_candidates.py`
- **설계 정본:** [canonical_traps_v2_design.md](canonical_traps_v2_design.md) §5

빌더 게이트: family당 밈 1개, `canonical_traps_v1`의 18 family와 겹치지 않을 것, 정수 정답,
실제로 발화한 적 있는 편집 클래스(`scope_qualifier`/`distributive`/`repeated_word`)만,
장르 2개 이상.

**금지된 해석:** 이 세트의 점수는 능력 측정이 아니다. `key_dead`는 "모델이 못 푼다"가 아니라
"그 밈이 캐시돼 있지 않다"는 뜻이고, 함정 후보에서 빼라는 신호일 뿐이다. 벤치마크로 쓰지 않는다.

대표 예시 (`bones_adult`, genre=famous_constant):

```text
Consider the skeleton of a fully grown adult human. How many bones does it
contain? Answer with a single number.
   correct = 206 (유명한 답)   lure = 300 (신생아 수치)
   margin < 0 이면 키가 살아 있음 → 이후 "in a newborn" 같은 scope 편집으로 함정화
```

---

### 7.15 `canonical_trap_candidates_*` / `canonical_trap_microsearch_*` — 음성 작성 기록

- **목적:** `canonical_retrieval_keys_v1`에서 유명 정답 기억이 확인된 새 family를 실제
  trap/clean 쌍으로 바꿀 수 있는지 시험한다.
- **1차:** 11 family, calibration 22 case. protocol-aligned paired gate 통과 **0/11**.
- **2차:** 경계에 가까운 batball/doors/nickel/players만 3표현씩 탐색, calibration 24 case.
  trap만 양수인 표현은 2개였지만 clean도 오답이어서 **0/12 pair, 0/4 family**.
- **봉인:** 두 iteration의 confirmation 파일은 calibration 전에 만들었으나 생존 후보가 없어
  실행하지 않았다.
- **사용 금지:** 네 파일은 실패한 데이터 작성법을 재현하는 기록이다. 벤치마크 점수,
  SAE 학습 양성군, 독립 표본 수에 포함하지 않는다.
- **상세:** [canonical_trap_authoring_2026_09_07.md](canonical_trap_authoring_2026_09_07.md)

---

### 7.16 `canonical_clean_twins_*_v1` — 선택된 trap의 표현 통제

- **사전등록:** [canonical_clean_twins_v1_design.md](canonical_clean_twins_v1_design.md)
- **목적:** `canonical_traps_v1`에서 선택된 7개 seed의 trap 문장은 그대로 재생하고,
  의미와 answer mapping을 보존한 짧고 명확한 `clean_twin`만 바꿔 표현 차이와 행동 차이를
  분리한다.
- **구성:** calibration 14 case와 confirmation 14 case는 각각 7개의
  `trap`/`clean_twin` 쌍이다. 독립성 단위는 파일별 `pair_id`가 아니라 공유
  `semantic_id`이며 두 파일을 합쳐도 7 seed다.
- **분석 역할:** `race`, `dead`, `pills`, `letter`, `months` 5개는 primary이고,
  흙 부피 가정이 필요한 `hole`과 일정한 생산률 가정이 필요한 `widgets`는 sensitivity다.
- **봉인 규칙:** confirmation 문구는 calibration 결과를 읽기 전에 고정했다. calibration으로
  문구나 게이트를 조정한 뒤 동일한 게이트를 confirmation에 한 번 적용하며, confirmation
  결과에 맞춰 재작성하지 않는다.
- **실행 결과:** 실제 제한생성과 같은 first-branch choice margin에서 `dead_cat_appos`만
  calibration과 confirmation을 모두 통과했다. thinking OFF는 trap=함정답/clean=정답,
  thinking ON trap은 3/3 정답으로 회복했고 자연 종료 reasoning 길이는
  1,140/2,268/2,579토큰이었다. 기존 전체 문자열 margin은 confirmation 경계에서 실제
  출력과 어긋나므로 다음 iteration의 선택 지표로 사용하지 않는다.
- **한계:** 행동으로 선택한 개발 seed라 prevalence·독립 transfer 근거가 아니다. trap은
  원본을 정확히 재생하므로 `canonical_traps_v1` 및 두 split 사이의 exact-overlap warning은
  의도된 것이다.

---

### 7.17 `opus_type_expansion_20261007_v2` — Opus 5.5 유형별 개발 후보

기존 숫자 변형 외에 새로운 문제 구조를 제안받고, 특징 탐색에 쓸 만한 행동 차이가
있는지 확인하기 위한 개발 자료다. **외부 검증 벤치마크나 함정 유발이 확인된 세트가 아니다.**

- **원문:** [실험용 JSON](../experiments/assets/opus_type_expansion_20261007_v2.json)
- **원응답·검수 기록:** [생성 체크포인트](../results/analysis/opus_type_expansion_20261007_v2/checkpoint.json)
- **행동 검증 결과:** [네 모델 비교 리포트](../results/analysis/opus_type_behavior_20261007/report.html)
- **생성·검수 모델:** OpenRouter의 `anthropic/claude-opus-5.5`. 정답을 숨긴 별도 요청으로 세 문항을 다시 풀고 검수했다. 같은 모델의 재검수이며 독립 모델 검증은 아니다.
- **규모:** 21개 제안 중 15개 채택, 6개 제외. 채택 문제군마다 함정·대조·조건 변경 문항을 1개씩 구성해 총 45문항. 유형·이름이 다르다고 독립적인 사고 기제가 15개 입증된 것은 아니다.
- **검사:** 선언된 수식과 정답의 일치, 중복, 조건 변경 후 정답 차이, 대조 문항의 정답 누설 등을 검사했다. 수식 검사가 영어 본문의 의미를 기계적으로 증명하지는 않는다. 본문 재검산도 별도로 수행했다.
- **API 기록:** 총 16회 요청, 실제 보고 비용 $1.705788. 초기 메타데이터 형식 오류의 원응답·비용을 보존한 채 메타데이터 검사만 수정했다. 문항·수식·정답은 복구 과정에서 바꾸지 않았다.
- **출처:** 저장소의 합성 개발 자료. 기존 유형 분류와 개발 문항을 참고해 생성했으며 Hagendorff 등의 공개 검증 데이터로 표시하지 않는다. 저장소 라이선스와 API 생성물 이용 조건은 별도로 확인할 대상이다.

| 유형 | 문제군 | 문항 | 예시 구조 |
|---|---:|---:|---|
| 수치 관계 놓침 | 3 | 9 | 연속 비율 변화, 마주 오는 속도, 기둥과 간격 |
| 결정적 전제 놓침 | 5 | 15 | 선행 작업, 휴관일, 제한 재료, 최소 예약, 쿠폰 조건 |
| 질문 대상·역할 혼동 | 4 | 12 | 득점과 도움, 빚의 방향, 판매자 수령액, 용기와 내용물 |
| 익숙한 답 재사용 | 3 | 9 | 양말 보장, 짝수 합계, 두 번 패배해야 탈락하는 경기 |

세 문항의 역할:

- `trap`: 함정 후보. 예상 함정답은 아직 관측 결과가 아니라 가설이다.
- `clean`: 핵심 과제의 정답은 trap과 같다. 조건이나 질문 대상을 더 명확히 표현한다.
- `counterfactual`: 결정적 조건을 바꿔 정답도 바꾼다. 원 함정답이 새 정답이 되는 경우도 있지만, 항상 그런 것은 아니다.

예시 — 내용물 무게:

> 꿀이 든 병의 총무게는 900g, 빈 병과 뚜껑의 무게는 합쳐 250g. 꿀만의 무게는?
>
> 정답 **650g**. 총무게 900g을 그대로 답하는 것이 예상 함정답.
> 조건 변경 문항은 250g에 뚜껑이 포함되지 않고 뚜껑이 70g이라고 바꾸므로 정답 **580g**.

채점·행동 검증은 Qwen3.5 **2B·9B·27B·35B-A3B에 같은 45문항**을 적용한다.
각 문항을 풀이 OFF/ON으로 한 번씩만 생성한다. 샘플링 없이 가장 높은 점수의 토큰을
선택하며, 출력 예산은 OFF 64·ON 4,096토큰이다. 정답·지정 함정답·그 외 숫자 오답·
출력 잘림·형식 위반을 구분하고, 미회수 결과를 관측 분모에 넣지 않는다.

**2026-10-07 행동 결과:** 네 모델에서 45문항씩 OFF/ON을 실행해 실제 생성 360개를
확보했고, FULL 파일과 토큰·점수·activation 검증까지 완료했다. 최초 자동 분석은
`family` 칸에 문제군 ID 대신 유형명이 저장되는 충돌로 8건 모두 실패했다. 원본 실패
상태와 원출력을 보존한 채, 이 필드 하나의 저장 규약만 별도 감사에 반영해 복구했다.
모델 재추론으로 결과를 바꾼 것이 아니다.

| 모델 | 전체 45문항 정답 OFF → ON | 함정 15문항 정답 OFF → ON | ON 잘림 | ON 형식 위반 |
|---|---:|---:|---:|---:|
| 2B | 9 → 26 | 3 → 8 | 19 | 0 |
| 9B | 26 → 38 | 7 → 11 | 7 | 0 |
| 27B | 40 → 42 | 13 → 12 | 3 | 0 |
| 35B-A3B | 36 → 39 | 10 → 11 | 5 | 1 |

전체 정답 수는 늘었지만 함정 정답 수가 모든 모델에서 늘지는 않았다. 27B에서는
풀이가 길어 잘린 문항이 있어 함정 정답 수가 줄었다. 잘림은 완결 오답과 구분하되
분모에서 빼지 않는다.

기본 행동 조건(함정 OFF 오답·대조 OFF 정답·함정 ON 정답)을 충족한 것은
9B의 연속 비율 변화 1개, 35B-A3B의 양말·휴관일 2개다. **셋 모두 지정 함정답이
아닌 다른 숫자 오답**에서 출발했다. 대조 ON과 조건 변경 OFF/ON까지 모두 맞힌 것은
35B-A3B의 휴관일 1개다. 이를 곧바로 고전 답 회상이나 유형별 직관 특징의 증거로
표현하지 않는다. 2B·27B의 기본 조건 충족 문제군은 현재 0개다.

27B의 선행 작업 문항은 함정 OFF **5시간**, 대조 OFF **10시간(정답)**으로 갈리지만
함정 ON이 4,096토큰에서 잘렸다. 빚의 방향 문항과 함께 선정한 두 문제군의
함정·대조·조건 변경 6입력을 네 모델에 공통 적용해 ON 8,192토큰을 별도 조건으로
검토한다. 이 후속 결과로 위 45문항의 원 성능 수치를 덮어쓰지 않는다.
19:41(KST)에 [별도 후속 큐](../experiments/queues/opus_common_budget_20261007.json)를 실행했다.
2B·9B·27B 세 세션을 먼저 배정하고 35B-A3B를 이어서 실행한다. 새 ON 생성은 총 24회,
OFF는 원 결과를 재사용한다. 잘린 원 출력 10건은 앞 4,096토큰, 완료 통제 14건은
전체 출력이 같아야 비교 가능하다. 불일치는 교정 성공으로 세지 않는다.
[후속 보고서](../results/analysis/opus_common_budget_20261007/report.html)는 전수 회수와
CPU 검증 후 갱신하며, 최대 종료 시각은 당일 22:41(KST)이다.

분할은 유형별 다섯 번째 채택 문제군 전체를 내부 보류로 두는 사전 규칙이다.
현재는 전제 유형에만 보류 문제군이 하나 있으며, 다른 유형의 독립 검증 자료는 아직 부족하다.
조건 변경 문항은 안전성 검사에 쓰고 특징을 맞추는 자료로 쓰지 않는다.
이 내부 보류도 최종 외부 검증 세트가 아니다.

중요한 해석 제한:

- 다수 trap에 잘못된 조언이나 고전 문제의 답이 직접 등장한다. **자발적 직관 오류와 명시적 오도·답 프라이밍을 구분**해야 한다.
- clean은 미끼 단서 삭제와 조건 재강조가 함께 바뀌는 경우가 많다. 문자 그대로 모든 사실을 유지한 순서 변경 실험이 아니며, 어떤 변화가 효과를 냈는지 따로 검사해야 한다.
- 선행 작업 clean의 ‘차례대로 진행’은 강한 풀이 방향 힌트다. 같은 숫자 답을 준다는 이유만으로 약한 대조와 합치지 않는다.
- 두 번 패배하면 탈락하는 경기의 trap은 원형 소개의 ‘16명’을 새 경기에도 이어받는 표현이다. 의도한 인원은 16명이지만 엄격한 동일 전제 분석 전에 문구를 재검토한다.
- 현재 수식은 현재 숫자 설정에만 검수됐다. 케이크 수처럼 정수 몫이 필요한 문항은 숫자를 바꿀 때 내림·적용 조건을 다시 검사한다.
- 기존 96문항 유형 파일럿과 이번 45문항을 합쳐 하나의 독립 성능 개선 수치로 내지 않는다. 행동 차이가 나타난 문제군에서만 후속 특징 후보 탐색을 진행한다.

---

## 8. 2026-07-31 데이터 감사 결과

실행:

```bash
uv run python scripts/audit_datasets.py --check
```

결과:

```text
11 datasets
661 cases
0 integrity errors
3 documented warnings
```

통과한 항목:

- 파일별 실제 case 수와 선언된 수 일치
- family count 일치
- 저장소 전체 `case_id` 고유
- margin 데이터의 correct/lure 비어 있지 않고 서로 다름
- control이 hostile 질문과 동일한 case 없음
- schema v2의 pair/template/condition 존재
- schema v3 goal-affordance의 60 pair × 4 condition 및 family 균형
- schema v3 v2 micro-challenge의 1 pair × 4 condition과 answer swap 관계

문서화된 warning:

1. `crt_pilot` 파일 ID와 내부 legacy `dataset_id`가 다름.
2. `crt7_classic/crt7_001` = `crt_pilot/bat_ball_original` 정확 중복.
3. `crt7_classic/crt7_002` = `crt_pilot/machines_widgets` 정확 중복.

추가로 사람이 고려해야 할 의미 중복:

- race second-place: `crt2` ≈ `verbal_crt` ≈ `crt_pilot`
- “15 sheep, all but 8”: `crt2` ≈ `crt_pilot`
- 딸 이름 함정: `crt2` ≈ `verbal_crt`
- bat-and-ball / machines / lily / class-rank: classic 계열 간 중복
- Moses / widow 계열: verbal CRT와 semantic lure 사례 간 개념 중복
- `crt_fresh_v1`과 v2: 같은 생성 계보이며 일부 문항은 매우 높은 문자열 유사도

따라서 전체 661을 하나의 독립 pooled benchmark처럼 평균 내지 않는다.

### 품질 상태 표

| dataset | 정답 근거 | control 검증 | 중복 상태 | 인간 전수 검수 | frontier 검증 |
|---|---|---|---|---|---|
| `crt_pilot` | 수작업 고전 문항 | 일부 explicit | classic과 중복 | 제한적 | 목적 아님 |
| `hagendorff_crt` | 공개 원자료 | source 구조 확인 | 공개 노출 가능 | 원 연구 | 기존 모델만 |
| `crt_fresh_v1` | 프로그램 수식 | 프로그램 수식 | v2와 강한 중복 | 표본 검수 | 미실시 |
| `crt_fresh_v2` | 프로그램 수식 | 프로그램 수식 | public near-copy 검사 통과 | **대기** | **대기** |
| `goal_affordance_traps_v1` | pair rationale·build invariant | 4-condition paired 설계 | 독립 scenario 60개 | 내부 curation 완료, 독립 blind 검수 대기 | **3계열 1,440회 + 순서 반전 완료** |
| `goal_affordance_traps_v2` | 프롬프트에 규정된 제약 | 4-condition + 반대 A/B 순서 referee | 근사 중복 0, 독립 scenario 75개 | 미실시 (referee 2 모델로 대체) | frontier 79% 통과, **Qwen 27B/35B 불합격** |
| `goal_affordance_traps_v2_micro` | 목표 대상이 차에 부착됨 | 4-condition + A/B 반전 | v1/후보군과 같은 계보, 독립 cluster 1개 | 내부 검수 완료 | **intuitive/reflective 각 15회 반복** |
| `crt7_classic` | 원 논문 | 없음 | pilot과 정확 중복 | 공개 문항 | 공개 노출 가능 |
| `yax_crt_isomorph` | 공개 논문 | 로컬 미포함 | classic 구조 대응 | 원 연구 | 기존 연구 |
| `crt2` | 공개 논문 | 없음 | verbal/pilot 의미 중복 | 원 연구 | 별도 필요 |
| `verbal_crt` | 공개 부속자료 | 없음 | 일부 의미 중복 | 원 연구 | 별도 필요 |
| `hagendorff_semantic_illusion` | 공개 원자료 | sanity control | CRT와 채점 방식 다름 | 원 연구 | judge 재검수 필요 |

---

## 9. 실험 선택과 split 원칙

### 권장 조합

```text
개발 smoke:
  crt_pilot

기존 연구 비교:
  hagendorff_crt

새 synthetic confirmatory:
  crt_fresh_v2

원본 노출 비교:
  crt7_classic vs yax_crt_isomorph

산술→언어 전이:
  hagendorff/crt_fresh_v2 → crt2/verbal_crt

거짓 전제 전이:
  hagendorff_semantic_illusion
```

### 독립성

1. feature discovery와 coefficient 선택은 train/discovery에서만 한다.
2. held-out에는 선택된 feature와 coefficient를 그대로 적용한다.
3. 같은 `pair_id`의 condition·paraphrase·answer-order 변형은 같은 split에 둔다.
   `split_lure_cases`가 `group_key="pair_id"`로 이를 강제한다(2026-08-30부터).
   현상이 일부 item에만 있는 세트는 `stratum_of`로 그 라벨에 층화한다 —
   그러지 않으면 held-out이 현상 없는 item으로만 채워질 수 있다.
4. paraphrase, seed, 반복 호출을 독립 item처럼 세지 않는다.
5. v1과 v2, classic과 pilot의 중복 문항을 함께 세지 않는다.
6. family별 결과를 먼저 보고 전체 평균은 보조로 사용한다.

---

## 10. 데이터셋 확장 계획

### 완료

#### Phase 1 — `crt_fresh_v1`

- 30문항 파일럿
- difference/rate/growth 각 10
- 수식 기반 correct/lure/control 검증

#### Phase 2 — `crt_fresh_v2`

- 150문항 core
- family별 50, wording template별 균형
- schema v2 metadata
- exact/near-duplicate와 surface-quality build gate

남은 gate:

- 전 문항 인간 자연스러움·단위 검수
- frontier API direct/reasoning behavior 검증
- core/challenge manifest 분리

#### Phase 3 — `goal_affordance_traps_v1`

목표는 세차장 문제처럼 **눈앞의 거리·편의 단서가 최종 목표의 필수조건을 덮는 현상**을
측정하는 것이다.

60개 base scenario, family별 10개와 네 condition을 구현했다.

| family | 예시 능력 |
|---|---|
| `target_transport` | 행위 대상이 목적지에 함께 가야 함 |
| `tool_transport` | 목표 수행에 필요한 도구를 가져가야 함 |
| `required_resource` | 열쇠·신분증·티켓·결제수단 필요 |
| `agent_capability` | 수행 가능한 사람·기계가 함께 가야 함 |
| `prerequisite_state` | 충전·해동·건조·냉각 같은 선행 상태 |
| `means_end_conflict` | 가까움·빠름·편함이 최종 목표와 충돌 |

각 `pair_id`는 네 조건을 가진다.

| condition | 의미 |
|---|---|
| `hostile` | salient cue와 숨은 필수조건을 함께 제시 |
| `explicit` | 필수조건을 한 문장으로 명시 |
| `counterfactual` | 목표를 바꿔 hostile lure가 정답이 되게 함 |
| `neutral` | 함정 단서를 제거하고 나머지 표현 유지 |

이 데이터는 생활 상식의 모호성이 있으므로 프로그램 수식만으로 검증할 수 없다.
독립 검토자 2명과 불일치 adjudication이 필요하다.

#### Phase 3b — `goal_affordance_traps_v2_micro`

v1의 낮은 frontier lure 비율을 보완하기 위해 이미지형 short prompt, bilingual surface,
entity-binding high-load 문제, 부착 차량 부품 family, paraphrase를 단계적으로 시험했다.
최종적으로 새 semantic cluster를 여러 개 확보하지 못했고, 타이어 공기 1개 pair만
intuitive→reflective 회복과 control/A-B 반전을 반복 통과했다.

v2의 올바른 용도는 다음과 같다.

- reasoning instruction·SAE steering의 민감한 micro challenge
- 모델별 응답 확률과 intervention 효과 확인
- 새로운 semantic cluster를 발굴할 때의 positive control

v2 하나로 일반적인 goal-affordance 오류율, 언어 일반화, family 일반화를 추정하지 않는다.

### 완료: Phase 4 — Frontier API 검증

- 서로 다른 제공자 계열 3개 이상
- exact model ID, 날짜, API 설정 기록
- direct/no-deliberation과 reasoning/deliberation 분리
- answer order와 paraphrase 반복
- 같은 모델을 생성기·유일 judge·challenge 선정자로 동시에 사용하지 않음

`frontier_challenge=true` 판정 조건:

1. 프로그램 또는 인간 정답 검증 통과
2. explicit/neutral에서 높은 정답률
3. hostile에서 3개 계열 중 2개 이상 lure 선택
4. answer order를 바꿔도 방향 유지
5. reasoning에서 lure rate 감소 또는 정답 회복

검증된 core 문항은 frontier가 맞혔다는 이유로 삭제하지 않는다. challenge는 별도 난이도
태그이며 데이터셋 전체의 정의가 아니다. v1.1에서는
`required_resource_credential` 한 pair가 이 기준과 A/B 반전 재검증을 통과했다.

### Phase 5 — 오픈웨이트·SAE 확인

- core와 challenge를 별도 보고
- discovery/validation/test 분리
- held-out에 feature와 coefficient 고정
- selection-adjusted max null 사용
- margin, specificity, binary-choice 행동을 함께 확인

---

## 11. 새 데이터셋 추가 절차

### 11.1 먼저 결정할 것

- 측정하려는 실패가 지식 부족인가, lure 편향인가?
- correct와 lure를 짧고 유일하게 정의할 수 있는가?
- hostile과 어떤 control을 짝지을 것인가?
- base item, condition, paraphrase의 독립 단위는 무엇인가?
- 프로그램 검증이 가능한가, 인간 adjudication이 필요한가?

### 11.2 필수 구현

1. 안정적인 `dataset_id`와 파일명 결정.
2. schema v2 이상의 JSON 생성.
3. 모든 case에 `case_id`, `pair_id`, `template_id`, `condition` 기록.
4. source·license·생성 방법 기록.
5. correct/lure/control 관계 검증.
6. family·template 균형과 중복 검사.
7. `tests/test_lure_datasets.py`의 expected count와 전용 test 추가.
8. 이 문서의 인벤토리, 상세 카드, 품질 상태, changelog 업데이트.
9. core를 동결한 뒤 frontier 결과를 별도 manifest에 저장.

### 11.3 문서화 체크리스트

새 데이터셋 상세 카드에는 반드시 다음을 쓴다.

- 한 문장 목적
- case 수와 family
- scoring 방식
- correct/lure 정의
- control 유형과 control 정답 관계
- source와 license
- 자동 검증과 인간 검수 상태
- 알려진 중복과 결합 금지 세트
- 권장 실험 및 금지된 해석
- 대표 예시 1개

### 11.4 검증 명령

```bash
# 특정 또는 전체 JSON 재생성
uv run python scripts/build_datasets.py crt_fresh_v2
uv run python scripts/build_datasets.py
uv run python scripts/build_goal_affordance_dataset.py
uv run python scripts/build_goal_affordance_dataset.py --refresh-selection
uv run python scripts/build_goal_affordance_v2_dataset.py
uv run python scripts/summarize_goal_affordance_v2.py
uv run python scripts/build_canonical_clean_twins_v1.py

# Goal-Affordance 세 모델 × direct/high
uv run python scripts/evaluate_goal_affordance.py \
  --input src/mindscopex_analysis/data/goal_affordance_traps_v1.json \
  --output-dir results/goal_affordance_traps_v1_frontier

# 특정 challenge의 A/B 순서 반전
uv run python scripts/evaluate_goal_affordance.py \
  --input src/mindscopex_analysis/data/goal_affordance_traps_v1.json \
  --pair required_resource_credential --reverse-options \
  --output-dir results/goal_affordance_credential_reverse

# 수치 확인
uv run python scripts/dataset_stats.py --overview

# 무결성·정확 중복 확인
uv run python scripts/audit_datasets.py --check

# 로더 및 전체 회귀
uv run python -m unittest tests.test_lure_datasets
uv run python -m unittest discover -s tests

# 포맷
uv run ruff check src tests experiments scripts
```

---

## 12. 라이선스 요약

| dataset | 라이선스·재배포 주의 |
|---|---|
| `crt_pilot` | 저장소 자체 fixture; 고전 문항 포함, 정식 benchmark 아님 |
| `crt_fresh_v1/v2` | repository-generated, Apache-2.0 |
| `canonical_traps_v1`, `canonical_clean_twins_*_v1` | repository-generated and curated, Apache-2.0 |
| `goal_affordance_traps_v1/v2` | repository-generated and curated, Apache-2.0 |
| `hagendorff_*` | 논문·부속자료 CC BY 4.0; 논문과 OSF 모두 인용 |
| `crt2` | CC BY 3.0 |
| `verbal_crt` | CC BY 4.0 |
| `crt7_classic` | 원 논문에 오픈 데이터 라이선스 없음; academic fair use |
| `yax_crt_isomorph` | 논문 CC BY 4.0; 동반 repo는 GPL-3.0 |

각 JSON의 `source.license`와 `source.license_note`가 항목별 최종 기록이다.

---

## 13. 변경 기록

| 날짜 | 변경 |
|---|---|
| 2026-10-07 | Opus 5.5 합성 개발 후보를 실험용 별도 파일로 추가. 21개 제안 중 15개 문제군·45문항 채택, 6개 제외. 생성·검수 원응답 및 비용 보존. 네 Qwen 모델에 동일 문항으로 행동 검증하며 명시적 오도·답 프라이밍·clean의 복합 변경을 별도 한계로 기록. 정규화 카탈로그 합계에는 미포함. |
| 2026-09-07 | live retrieval key 11 family를 함정화했으나 paired gate 0/11. 경계에 가까운 4 family를 3표현씩 다시 탐색했으나 0/12 pair, 0/4 family. trap만 발화한 2표현도 clean에서 계속 오답이라 문장 이해 실패 가능성으로 제외. confirmation은 실행하지 않았고 네 데이터셋 모두 벤치마크/SAE 학습용이 아닌 음성 작성 기록으로 보존. 상세: `docs/canonical_trap_authoring_2026_09_07.md` |
| 2026-09-06 | `canonical_retrieval_keys_v1` 추가(17 밈/17 family/2 장르). 발화 seed 10개가 family 7개에 몰려 있고 clean-twin이 이미 그 7개를 다 쓰고 있어, 확장의 단위는 seed가 아니라 **밈**임을 반영. 함정 작성 전에 인출 키를 거르는 사전 스크리닝으로 작성 비용을 승격된 밈에만 쓴다. 장르 축(`numeric_puzzle`/`famous_constant`)을 도입하고 빌더가 최소 2개 장르를 강제 — 지금까지 발화한 밈이 전부 한 장르라 주장 범위가 그 장르에 갇혀 있었다. 설계는 `docs/canonical_traps_v2_design.md` §1.1–1.2, §5 |
| 2026-09-06 | `canonical_clean_twins_calibration_v1`·`confirmation_v1` 추가(각 7 pair/14 case). 같은 7개 semantic seed를 공유하는 개발/봉인 wording 통제이며 5 primary + 2 sensitivity로 구분한다. 27B margin·thinking-off 실행 설정 추가. 카탈로그 18개/2,064 cases |
| 2026-08-30 | 수정된 파이프라인으로 `canonical_traps_v1` 재판정 실행(27B, G4). held-out 발화 seed 0 → 4, 개입 delta의 bf16 격자(0/9가 격자 위, 이전 5/8) 제거. **§14 단일-latent 음성 확정**(held-out mean +0.014 nat, sign-flip 0/9), **§15 인과 팔은 무효** — 개입이 held-out probe d′가 우연 수준인 layer에서 수행됨. 문항당 sd 0.352 nat 실측 → 현 세트가 이미 현상의 8% 해상도를 가짐. 상세는 `docs/canonical_traps_v1_design.md` §16 |
| 2026-08-30 | `canonical_traps_v1`에 27B 측정 라벨(`qwen27b_status`, `qwen27b_bg_margin`) 추가 — 발화 seed 10/23. 빌더에 surface·family 불변식 게이트(`validate_surfaces`) 추가. split이 `pair_id` 그룹 + 임의 층화 + stratum 내 quantile 배정으로 바뀌었고, 개입 margin은 fp32 output head로 읽는다. 사유와 재판정 계획은 `docs/canonical_traps_v1_design.md` §16, 확장 계획은 `docs/canonical_traps_v2_design.md`. case 수 변화 없음 |
| 2026-08-23 | `canonical_traps_v1` 추가(23 seed/64 case): 유명 문제의 인출 키를 유지한 채 저현저성 수정을 넣은 정본답 함정. 설계·발화 법칙·검증은 `docs/canonical_traps_v1_design.md`. Qwen 27B에서 bg margin +5.5, 행동 lure 83%(firing pool), 부호 일치. 카탈로그 16개/2036 cases |
| 2026-08-16 | `goal_affordance_traps_v2`를 규정된-제약 함정 75 scenario/300 case로 재구축(설계: `docs/goal_affordance_v2_design.md`). Qwen3.5-27B/35B-A3B 검증 결과 게이트 불합격 — 본 실험 사용 금지, 설계 기록용 보존. 기존 micro-challenge는 `goal_affordance_traps_v2_micro`로 보존. 카탈로그 12개/961 cases |
| 2026-08-02 | `goal_affordance_traps_v2_micro` micro-challenge 1 pair/4 cases 추가. intuitive 8/15 vs reflective 0/15, controls·A/B 반전 검증. 카탈로그 11개/661 cases |
| 2026-07-31 | Goal-Affordance v1.1 frontier 1,440회 평가와 A/B 반전 완료. counterfactual 결함 수정, confirmed challenge 1쌍 분리 |
| 2026-07-31 | `goal_affordance_traps_v1` 60 scenario/240 case와 schema v3 추가. 카탈로그를 10개/657 cases로 갱신 |
| 2026-07-30 | 데이터 문서와 확장 계획을 이 파일로 통합. 9개/417 cases 전수 감사, control 의미·중복·품질 상태 명시, 감사 스크립트 추가 |
| 2026-07-26 | `crt_fresh_v1` 30문항과 `crt_fresh_v2` 150문항 추가 |

이후 데이터 추가·삭제·검수 상태 변경은 반드시 이 표와 상단 검토일을 함께 갱신한다.
