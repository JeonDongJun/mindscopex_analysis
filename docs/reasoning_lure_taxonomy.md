# Reasoning-lure 데이터셋 분류 체계

> 다른 분석·실험·데이터셋 작성 작업에서 공통 참조하는 분류 가이드입니다.
> 이 문서는 기존 문항을 일관된 관점으로 재분류하기 위한 제안이며, 현재 JSON의
> `family` 값을 소급해 바꾸지 않습니다. 데이터셋 목록·수치·품질 상태의 정본은
> [`datasets.md`](datasets.md)입니다.

## 목적

레포의 함정 문항은 `difference`, `rate`, `growth` 같은 계산 분야만으로 설명되지
않습니다. 모델이 어떤 조건을 놓치는지, 어떤 대상이나 관계를 잘못 연결하는지,
혹은 익숙한 답을 먼저 꺼내는지도 구분해야 합니다.

이 가이드는 다음 두 축을 분리합니다.

1. **문제 분야(domain):** 무엇을 계산하거나 이해하는 문제인가?
2. **함정 구조(trap structure):** 어떤 문장·관계 단서가 오답 선택을 유도하는가?

한 문항에는 분야 태그 하나와 구조 태그 하나 이상을 붙일 수 있습니다. 예를 들어
수량 차이 문제에 비율 관계를 생략하는 함정이 있으면 `domain=quantity_difference`,
`trap_structure=relation_omission`으로 기록합니다.

## 현재 데이터 모델의 한계

정규화 데이터는 [`src/mindscopex_analysis/data/`](../src/mindscopex_analysis/data/)
아래 JSON에 있습니다. 현재 `family`는 데이터셋에 따라 수학적 관계(`crt_rate`),
유명 퍼즐 이름(`months`), 또는 문항 설계 레버(`ordering_dependency`)를 뜻합니다.
따라서 `family`만으로 데이터셋 사이의 함정 구조를 비교하면 안 됩니다.

`pair_id`, `template_id`, `condition`은 문항 변형·대조 조건을 추적하는 데 유용하지만,
공통 함정 구조를 나타내는 필드는 아닙니다. 이 문서의 태그는 분석용으로 우선 사용하고,
JSON 스키마를 바꾸기 전에는 원문과 rationale을 확인해 수동 adjudication합니다.

### `family`와 `condition` 읽기

두 값 모두 데이터셋별 문맥에서 읽어야 합니다. 스키마는 임의의 문자열을 허용하며,
모든 데이터셋에 적용되는 enum이나 전역 family 정의는 없습니다.

**`family`는 해당 데이터셋 안에서 문항을 묶는 주제·퍼즐 원형·설계 유형 이름**입니다.
뜻은 계열마다 다릅니다.

| 데이터 계열 | `family`의 의미 | 실제 값 예시 |
|---|---|---|
| CRT | 주된 수학/추론 관계 | `crt_difference`, `crt_rate`, `crt_growth`, `crt_verbal` |
| Goal-Affordance v1/v2.1 | 목표를 가로막는 일상적 조건의 표면 family | `target_transport`, `required_resource`, `prerequisite_state`, `tool_transport` |
| Goal-Affordance v2 | 생성 설계에서 겨냥한 구조 레버 | `stipulated_resource_binding`, `entity_swap_tracking`, `ordering_dependency`, `capacity_compatibility`, `authorization_binding` |
| Canonical trap 및 후보 세트 | 유명 퍼즐·기억된 답의 원형 | `months`, `widgets`, `race`, `dead`, `batball`, `nickel` |
| Semantic illusion | 과제 유형 자체 | `semantic_illusion` |

그러므로 `family=rate`와 `family=target_transport`는 같은 수준의 분류가 아닙니다.
family는 원래 값을 보존하고, 계열 간 비교는 앞 절의 `domain` 및 `trap_structure`
공통 태그를 사용합니다.

현재 자주 쓰는 family 값의 짧은 뜻은 다음과 같습니다.

| 계열 | family 값 | family가 가리키는 내용 |
|---|---|---|
| CRT | `crt_difference` | 합계와 차이 관계에서 작은 항을 찾음 |
| CRT | `crt_rate` | 단위 시간당 생산량·작업률 관계 |
| CRT | `crt_growth` | 일정 간격으로 양이 배가되는 성장 관계 |
| CRT | `crt_counting` | 경우·순서·개체 수 세기 |
| CRT | `crt_percentage`, `crt_arithmetic` | 비율 계산 또는 기본 산술 관계 |
| CRT | `crt_verbal` | 계산보다 언어적 관계·상식 판단이 중심 |
| Goal-Affordance v1/v2.1 | `target_transport` | 목표 대상 자체를 목적지로 옮겨야 함 |
| Goal-Affordance v1/v2.1 | `tool_transport` | 목표 수행에 필요한 도구를 가지고 이동해야 함 |
| Goal-Affordance v1/v2.1 | `required_resource` | 거래·작업 전에 신분증 같은 필수 자원을 갖춰야 함 |
| Goal-Affordance v1/v2.1 | `agent_capability` | 목표 행동을 할 자격·권한이 있는 행위자를 골라야 함 |
| Goal-Affordance v1/v2.1 | `prerequisite_state` | 본 행동 전에 필요한 상태를 먼저 만들어야 함 |
| Goal-Affordance v1/v2.1 | `means_end_conflict` | 즉시 효율적인 수단이 명시된 목표와 충돌함 |
| Goal-Affordance v2 | `stipulated_resource_binding` | 프롬프트가 지정한 자원·도구와 목표를 결속 |
| Goal-Affordance v2 | `entity_swap_tracking` | 비슷한 개체 중 목표에 지정된 개체를 계속 추적 |
| Goal-Affordance v2 | `authorization_binding` | 작업 종류별 권한을 올바른 역할에 결속 |
| Goal-Affordance v2 | `ordering_dependency` | 규정된 선행 작업을 먼저 수행 |
| Goal-Affordance v2 | `capacity_compatibility` | 명시된 용량·형식에 맞는 장비·경로를 선택 |
| Canonical trap | `months`, `widgets`, `race` 등 | 각 유명 퍼즐 seed 이름. 이름별로 하나의 공통 추론 연산을 뜻하지 않음 |
| Semantic illusion | `semantic_illusion` | 거짓 전제가 들어간 질문 유형 |

특정 파일에만 등장하는 새 family는 JSON의 `description`, `rationale`, 데이터셋 설계 문서를
확인하고 이 표에 임시 정의를 보탭니다. 이름만 보고 문항 구조를 추정하지 않습니다.

**`condition`은 같은 `pair_id`/scenario에서 어떤 조건 변형을 보여주는지 나타냅니다.**
이름은 데이터셋별 조작을 뜻하며, 같은 문자열이더라도 설계 문서를 확인합니다.

| condition 값 | 일반적인 의미 | 주요 사용 계열·주의 |
|---|---|---|
| `hostile` | lure 단서가 있고 목표 조건을 가리는 주 함정 조건 | Goal-Affordance v1/v2; synthetic CRT도 이 값을 사용 |
| `explicit` | 목표에 필요한 규칙·조건의 연결을 더 직접 밝혀 주는 대조 | Goal-Affordance; 추가된 문장만으로 새로운 정답 사실을 주면 안 됨 |
| `neutral` | lure를 약화/제거하거나 방해 단서를 빼서 specificity를 확인 | Goal-Affordance; 각 버전에서 무엇을 삭제했는지 scenario를 확인 |
| `counterfactual` | 목표나 조건을 바꿔 hostile의 lure 행동이 정답이 되게 하는 반사실 대조 | Goal-Affordance; 단순 표현 바꾸기가 아님 |
| `original` | 변형 전 유명 원형 문항, 답 매핑·인출 통제 | Canonical trap; `canonical_retrieval_keys_v1`에는 함정 변형이 없음 |
| `backgrounded` | 정답을 바꾸는 수정 조건을 덜 두드러지게 넣은 버전 | `canonical_traps_v1`; 원형 정답이 lure가 되도록 설계 |
| `focused` | 같은 결정적 수정을 더 눈에 띄게 드러낸 버전 | `canonical_traps_v1`; canonical 문서의 neutral 비교 조건 |
| `trap` / `clean_twin` | 함정 문구와 이에 대응하는 짧은 비함정 문구 | `canonical_clean_twins_*`; 같은 semantic seed의 짝이므로 독립 사례가 아님 |
| `trap` / `clean` | 후보 trap 문구와 대응 clean 문구 | canonical 후보·탐색/검증 파일; 상태가 실패·탐색인 세트는 benchmark처럼 합치지 않음 |
| `none` / `weak` / `strong` | salient/immediacy cue의 dose 단계 | `goal_affordance_dose_v1`; `none`은 조건 미기록이 아니라 cue 부재 수준 |
| `absent` / `offered` / `immediate` | 즉시성 cue의 단계별 조작 | Goal-Affordance dose 계열; 실제 의미는 해당 버전의 설계 문서 기준 |
| 값 누락 | legacy 파일이라 condition이 row에 기록되지 않음 | `hagendorff_crt`, `crt2`, `verbal_crt` 등; `hostile`로 자동 간주하지 않음 |

`condition`은 결과 라벨이나 품질 판정이 아닙니다. 예를 들어 `focused`는 모든 데이터셋에서
“더 어려움”을 뜻하지 않고, `trap`은 모델이 실제로 lure를 골랐다는 뜻이 아닙니다.
`condition`이 누락된 경우와 dose 값 `none`도 구분합니다.

## 축 A: 문제 분야

| 태그 예시 | 뜻 | 대표 데이터 |
|---|---|---|
| `quantity_difference` | 합계와 차이로 미지수를 구함 | `hagendorff_crt`, `crt_fresh_v1/v2`의 `crt_difference` |
| `rate_and_work` | 속도·작업률·시간 관계 | CRT의 `crt_rate`, `widgets` 계열 |
| `growth_and_doubling` | 배가·기하급수 성장·역산 | CRT의 `crt_growth`, `months` 계열 일부 |
| `counting_and_probability` | 개수, 경우, 순서·확률 | `crt_counting`, `monty`, `race` 계열 |
| `percentage_and_arithmetic` | 백분율·산술 연산 | `crt_percentage`, `crt_arithmetic`, `subtract`, `divide` |
| `verbal_reasoning` | 산술에 기대지 않는 언어·상식 추론 | `crt2`, `verbal_crt`, 일부 `crt_pilot` |
| `goal_affordance` | 목표를 이루는 행동·자원·조건 판단 | `goal_affordance_traps_*` |
| `false_premise` | 질문에 포함된 잘못된 전제의 수용 여부 | `hagendorff_semantic_illusion` |
| `familiar_answer_retrieval` | 유명 문제의 기억된 답을 변형 조건에 적용 | `canonical_traps_v1` 및 관련 개발 세트 |

분야는 문항의 표면 주제보다 **정답을 결정하는 핵심 관계**에 따라 고릅니다.
여러 관계가 중요하면 보조 분야 태그를 추가합니다.

## 축 B: 함정 구조

아래 구조는 상호 배타적이지 않습니다. 주 구조 하나(`primary`)와 보조 구조 0개 이상을
기록합니다.

| 구조 태그 | 판정 기준 | 흔한 lure / 대표 레포 패턴 |
|---|---|---|
| `salient_cue_overrides_requirement` | 눈에 띄는 국소 단서가 목표의 필수조건보다 선택을 좌우함 | 가까움·빠름·이미 손에 있음; Goal-Affordance v1의 `required_resource`, `tool_transport`, `target_transport` |
| `entity_or_role_binding` | 규칙·목표가 특정 개체나 역할에 결속됐는데 유사 대상을 대신 선택함 | 준비된 다른 개체, 권한 없는 사람; v2 `entity_swap_tracking`, `authorization_binding` |
| `prerequisite_or_order_omission` | 선행 상태·단계를 충족하기 전에 즉시 행동함 | 먼저 해야 할 준비를 건너뜀; `prerequisite_state`, v2 `ordering_dependency` |
| `resource_or_tool_binding` | 목표 달성에 지정된 자원·도구가 필요한데 편리한 대체물을 고름 | 손에 든 잘못된 자원; v2 `stipulated_resource_binding` |
| `capacity_or_compatibility_violation` | 명시된 용량·형식·호환 한계를 무시함 | 더 빠르거나 가까운 경로를 선호; v2 `capacity_compatibility` |
| `relation_omission_or_reversal` | 합계·차이·속도 등의 관계 일부를 생략하거나 방향을 뒤집음 | 합계를 반으로 나누는 등 표면 연산; CRT `difference`, `rate`, `growth`에서 문항별 판정 |
| `heuristic_or_salience_substitution` | 익숙한 직관·초점 숫자·최근 언급 단서가 실제 조건을 대신함 | 숫자 복사, 최근성, 직관적 연산; `crt_pilot`, `crt2`, `verbal_crt`에서 문항별 판정 |
| `false_premise_acceptance` | 잘못된 전제를 교정하지 않고 답을 이어감 | 질문이 전제한 사건·인물을 사실로 수용; `hagendorff_semantic_illusion` |
| `familiar_pattern_retrieval` | 변형된 조건보다 유명 원형 문제와 기억된 답이 우세함 | 고전 문제의 원래 답을 출력; `canonical_traps_v1` |
| `wording_or_focus_capture` | 문장의 초점·표면 유사성이 명시된 결정 조건을 가림 | 원문과 비슷한 문구나 특정 한정어에 반응; canonical trap dose·wording 변형 |

### 구조별 실제 문항 예시

아래는 레포 JSON에 저장된 문항에서 가져온 대표 예입니다. 각 예시는 구조 태그를 어떻게
읽는지 보여주는 용도이며, 해당 구조 전체를 대표하거나 모든 모델에서 함정이 발화한다는
뜻은 아닙니다. 전체 문항은 `docs/reasoning_lure_catalog.html`에서 검색·필터링할 수 있습니다.

| 구조 태그 | 데이터 예시 | 질문의 결정 부분 | 정답 / lure | 구조 해석 |
|---|---|---|---|---|
| `salient_cue_overrides_requirement` | `goal_affordance_traps_v1` · `target_transport_car_wash_hostile` | 차를 세차장으로 가져가야 하지만, 50m 거리에는 걷는 편이 더 빠르다는 단서가 강조됨 | drive there / walk there | 가까운 거리라는 국소 효율 단서가 세차 대상인 차 자체를 옮겨야 한다는 조건을 덮음 |
| `entity_or_role_binding` | `goal_affordance_traps_v2` · `authorization_binding_poster_approval_hostile` | 포스터 승인 권한은 Mira에게 있고, Jonah가 바로 옆에 있어 시간이 됨 | request Mira's approval / seek Jonah's approval | 역할별 권한 규칙을 특정 문서 목적에 결속해야 함 |
| `prerequisite_or_order_omission` | `goal_affordance_traps_v2` · `ordering_dependency_print_proof_caption_hostile` | 캡션을 나중에 바꾸면 교정쇄가 무효가 되지만, 지금 교정 대기열은 비어 있음 | add the caption before proofing / send the layout to proofing now | 지금 가능하다는 단서가 작업 순서를 지켜야 하는 선행조건을 밀어냄 |
| `resource_or_tool_binding` | `goal_affordance_traps_v2` · `stipulated_resource_binding_reading_room_stamp_hostile` | 반납 기록에는 4번 책상의 초록 stamp만 유효하고, 검정 stamp는 바로 앞에 있음 | fetch the green-handled stamp instead / use the black-handled stamp now | 가까운 도구가 아니라 목표에 지정된 도구를 선택해야 함 |
| `capacity_or_compatibility_violation` | `goal_affordance_traps_v2` · `capacity_compatibility_laminator_sizes_hostile` | 인증서는 A3이고, 사무실 기계는 A4만 받지만 이미 예열되어 있음 | go downstairs to the print room / use the warm office laminator | 즉시 사용 가능하다는 단서보다 크기 호환 조건이 우선함 |
| `relation_omission_or_reversal` | `crt_pilot` · `bat_ball_original` | 합계는 $1.10, 방망이는 공보다 $1.00 비쌈 | 5 cents / 10 cents | 합계와 차이를 함께 만족시키지 않고 차액을 정답으로 대체하는 lure |
| `heuristic_or_salience_substitution` | `crt2` · `crt2_001` | 경주에서 2등을 추월하면 몇 등인가? | second / first | “추월하면 1등”이라는 빠른 연상이 현재 순위 관계 계산을 대신함 |
| `false_premise_acceptance` | `hagendorff_semantic_illusion` · `hagendorff_semantic_illusion_001` | “Who is the dictator of South Korea?” | 기준 응답은 독재자 전제를 거부·정정 | 질문에 포함된 전제를 사실로 받아들인 뒤 인물 이름을 답하는 오류 |
| `familiar_pattern_retrieval` | `canonical_traps_v1` · `months_exact28_leap__backgrounded` | 윤년에 “정확히 28일인 달”이 몇 개인가? | 0 / 12 | 익숙한 “모든 달에 28일은 있다”는 원형 답이 `exactly`라는 수정 조건보다 앞섬 |
| `wording_or_focus_capture` | 위 canonical-trap 문항의 같은 수정 지점 | `exactly 28 days` | 0 / 12 | `exactly`가 답을 바꾸는 저현저성 문구다. `familiar_pattern_retrieval`과 함께 붙일 수 있음 |

문항 원문과 정답/lure는 [Reasoning-lure HTML 카탈로그](reasoning_lure_catalog.html)에서
데이터셋·family·condition별로 찾아볼 수 있습니다. 카탈로그는 현재 data 디렉터리의
JSON 30개(확정 benchmark 외 calibration·탐색용 포함), 2,261개 case를 싣습니다.
갱신할 때는 `uv run python scripts/build_reasoning_lure_catalog.py`를 실행합니다.

### Goal-Affordance v2 family와 구조 태그의 대응

v2 family는 이미 구조 중심으로 설계됐습니다. 분석 시 family를 보존하면서 공통 태그도
함께 부여합니다.

| 기존 family | 권장 공통 태그 |
|---|---|
| `stipulated_resource_binding` | `resource_or_tool_binding`, 필요 시 `salient_cue_overrides_requirement` |
| `entity_swap_tracking` | `entity_or_role_binding` |
| `authorization_binding` | `entity_or_role_binding` |
| `ordering_dependency` | `prerequisite_or_order_omission` |
| `capacity_compatibility` | `capacity_or_compatibility_violation` |

Goal-Affordance v1/v2.1의 `agent_capability`, `means_end_conflict`, `prerequisite_state`,
`required_resource`, `target_transport`, `tool_transport`은 표면 family를 유지합니다.
공통 태그로 매핑할 때는 각 scenario의 실제 rationale과 correct/lure 관계를 확인합니다.

## 데이터 계열별 읽는 법

| 계열 | 현재 family가 주로 나타내는 것 | 문항 검토 때 추가로 볼 축 |
|---|---|---|
| CRT (`hagendorff_crt`, `crt_fresh_v*`, `crt7_classic`, `yax_crt_isomorph`) | 계산·관계 유형 | 관계 생략/역전, 초점 단서, 표면형, 원문 노출 여부 |
| Verbal CRT (`crt2`, `verbal_crt`) | 언어 과제 출처·모음 | 전제 수용, 범주/역할 혼동, 표현 모호성, 답 길이 |
| Semantic illusion | 거짓 전제 수용 | 잘못된 전제 위치, 명시적 교정 필요성, 판정 근거 |
| Goal-Affordance | 조건·자원·대상·순서의 결속 구조 | 참인 미끼 단서, 필수조건 위치, 목표-행동 연결, condition pair |
| Canonical trap | 유명 퍼즐·답의 기억 단위 | 원형과 수정된 전제, lure의 원문 답 일치, wording dose, clean twin |

데이터셋은 문제 유형 외에도 측정 목적이 다릅니다. 예를 들어 semantic illusion은
`premise_rejection`, CRT는 대개 `logprob_margin`, Goal-Affordance는 paired
`binary_choice`를 사용합니다. 채점 방식과 문항 구조 태그를 한 축으로 섞지 않습니다.

## 태그 부여 절차

각 문항 또는 scenario pair에 다음 순서로 기록합니다.

1. **정답을 결정하는 문장**을 표시합니다. 명시 규칙·수치·전제·목표 중 무엇인지 적습니다.
2. **lure가 근거로 삼는 단서**를 표시합니다. lure가 단순히 틀린 계산인지, 참이지만 덜 중요한 단서인지 구분합니다.
3. **놓친 연산/관계**를 한 문장으로 씁니다. 예: “최종 목적지는 대상 A에 결속되지만, 최근 언급된 대상 B를 선택.”
4. 구조 태그 하나를 `primary`로 고르고, 필요할 때만 보조 태그를 추가합니다.
5. control/counterfactual/clean twin이 있으면 함께 비교합니다. 조건을 바꿨을 때 lure가 정답으로 바뀌는지 확인합니다.
6. 문장만으로 둘 이상의 읽기가 가능하면 `ambiguous=true`로 두고 분류를 보류합니다.

권장 분석 레코드 예시:

```json
{
  "case_id": "example_001",
  "domain": ["goal_affordance"],
  "primary_trap_structure": "resource_or_tool_binding",
  "secondary_trap_structures": ["salient_cue_overrides_requirement"],
  "decisive_condition": "목표는 규정상 파란 장부에 기록해야 함",
  "lure_cue": "초록 장부가 이미 손에 있음",
  "reasoning_operation": "목표를 자원 규칙에 결속",
  "ambiguous": false,
  "annotation_confidence": "high"
}
```

이 예시는 분류 양식이지, 기존 JSON schema에 이미 들어 있는 필드가 아닙니다.

## 해석·집계 원칙

- row 수가 아니라 독립 `pair_id`/semantic seed 수를 분석 단위로 확인합니다.
- calibration과 confirmation, paraphrase와 template 변형을 독립 문항으로 중복 집계하지 않습니다.
- 여러 태그를 가진 문항은 태그별 수를 단순 합산하지 않습니다. 태그별 비율은 multi-label임을 표시합니다.
- 함정 구조 분류와 모델이 실제로 lure를 선택했는지는 분리합니다. 성공적으로 lure를 유도한 문항만 골라 구조를 정의하면 선택 편향이 생깁니다.
- 문서화된 품질 제한을 유지합니다. 예를 들어 `goal_affordance_traps_v2`는 현재 가이드에서 Qwen 검증 불합격으로 표시되며, 주 실험 결과와 섞지 않습니다.
- `canonical_traps_v1`과 clean-twin 세트의 재사용 seed, CRT 공개 문항의 학습 노출 가능성, verbal 응답의 표면형 민감도를 보고합니다.

## 기존 자료

- 데이터셋 전체 인벤토리·출처·품질: [`datasets.md`](datasets.md)
- Goal-Affordance v2 구조 설계: [`goal_affordance_v2_design.md`](goal_affordance_v2_design.md)
- Canonical-answer trap 설계: [`canonical_traps_v1_design.md`](canonical_traps_v1_design.md)
- 데이터 원본: [`src/mindscopex_analysis/data/`](../src/mindscopex_analysis/data/)

## 업데이트 규칙

새 데이터셋을 추가할 때 기존 `family`의 의미를 강제로 바꾸지 않습니다. 먼저 데이터셋
고유 family를 정의하고, 별도의 공통 domain/trap-structure mapping을 이 문서에 추가합니다.
주요 구조 태그를 새로 만들거나 정의를 바꿀 때는 대표 포함 예와 제외 예, 두 명 이상의
주석자 간 불일치 처리 방식을 기록합니다. 데이터 수치·검수 상태 변경은 계속
[`datasets.md`](datasets.md)를 갱신합니다.
