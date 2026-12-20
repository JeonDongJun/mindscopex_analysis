# CT-OR Clear v0.2.0-dev: 이름·유형·영한 실제 문항 검토

검토일: 2026-11-15, Asia/Seoul. 동결된 영어 v0.2.0-dev의 문항을 그대로 인용하고 이해를 위한 한국어 번역을 덧붙였다. 한국어판을 모델에서 평가하거나 영문과 동등한 함정 효과를 검증한 자료는 아니다.

## CT-OR은 무슨 뜻인가

**CT-OR = Cognitive Traps: Open Response**이다. CT는 Cognitive Traps(인지·추론 함정), OR은 Open Response(보기가 없는 주관식 응답)를 뜻한다. 초기 한국어 설명은 **주관식 추론 함정 문항집**이었다. 추정한 확장이 아니라 초기 제목·manifest·생성기에 같은 정식 이름이 기록돼 있다.

| 근거 | 기록된 원문 |
| --- | --- |
| [docs/cognitive_traps_open_response_2026_11_03.md:1](../docs/cognitive_traps_open_response_2026_11_03.md) | `# CT-OR v1 — Cognitive Traps: Open Response` |
| [experiments/assets/cognitive_traps_open_response_v1_20261103/manifest.json:3](../experiments/assets/cognitive_traps_open_response_v1_20261103/manifest.json) | `"name": "CT-OR v1 — Cognitive Traps: Open Response",` |
| [scripts/build_cognitive_traps_open_response_20261103.py:27](../scripts/build_cognitive_traps_open_response_20261103.py) | `NAME = "CT-OR v1 — Cognitive Traps: Open Response"` |

`Clear`는 별도 약어가 아니라, 수치·개체·집합처럼 명확한 정답을 요구하도록 새로 설계한 계열을 구별하는 설명어다. 기존 제목의 OR을 다른 말로 재해석하지 않는다.

## 버전과 집계 단위를 구분하기

| 계열 | 고유 상황 수 | 의미 |
| --- | ---: | --- |
| CT-OR v1 | 48 | 객관식 보기 없이 답하도록 만든 초기 주관식 계열. 4조건이 있어 언어당 192입력. |
| CT-OR v2-30 | 360 | 12유형에 각 30상황을 배치. 언어당 1,440조건 입력. |
| CT-OR v3 | 175 | 적응적으로 수정한 영어 계열. 유형당 30개 균형판이 아니어서 -30 표기를 제거. |
| CT-OR Frontier-Observed v1.1.0 | 138 | 프론티어에서 지정 함정답을 관찰해 선별한 별도 뷰/계열. |
| **CT-OR Clear v0.2.0-dev** | **144** | 과제 정의까지 바꿔 명확한 답을 요구하는 새 개발 은행. 과거 138상황을 단순 개명한 자료가 아님. |

현재 Clear는 **12유형 × 12상황 = 144고유 상황**이다. 각 유형의 8개, 총96상황은 2026-11-14 탐색에 사용했고, 나머지48상황은 미조회 표현/과제 제시 틀이다. 같은 유형·템플릿의 매개변수 변형이 모두 통계적으로 독립이라는 뜻은 아니다.

| 역할 | 바뀌는 것과 유지하는 것 | 상황당 표현 수 |
| --- | --- | ---: |
| C, 대조 | T와 같은 사실·질문·정답을 중립적으로 배치. 풀이를 추가하지 않음. | 3 |
| T, 함정 | 같은 사실·질문·정답에서 괄호·순서·질문 위치·반복 배치를 조절. C와 사실 반복 횟수도 맞춤. | 3 |
| CF, 의미 반사실 | 사실·관계 또는 질문 대상을 바꿔 정답 변경. 144상황 모두 원래 lure가 CF의 정답. | 1 |
| P, 사실 순서 반전 | 같은 사실·질문·정답을 유지하고 사실 순서를 바꿈. 독립 저자가 새로 쓴 paraphrase는 아님. | 1 |

**총 144×8 = 1,152입력 표현**이다. 모델 응답·반복·조건·번역을 새로운 상황 수로 더하지 않는다. TSP는 Trap-Sensitive Pair, 즉 같은 모델·같은 표현쌍에서 C는 정답이고 T는 사전 지정 함정답인 상황이다.

## 12유형은 무엇을 검사하는가

12개는 작업 설계 분류이며, 서로 독립인 인간 인지 기전 12개가 입증됐다는 뜻은 아니다. 특히 뒤의 네 유형은 미결정 답에 치우쳤던 이전 과제에서 질문·정답의 의미를 바꾼 것이다.

| 유형 / 현재 ID | 해야 하는 연산 | 사전 지정한 지름길 | 이전 유형과의 관계 |
| --- | --- | --- | --- |
| 합계·차이 / `sum_difference` | 합계와 차이를 함께 써서 작은 값 또는 큰 값을 계산한다. | 합계에서 차이를 빼거나 더한 뒤 2로 나누지 않는다. | sum_difference 유지 |
| 병렬 작업률 / `work_rate` | 동시에 독립적으로 일하는 작업자·기계의 전체 처리 속도를 계산한다. | 병렬 기계 수를 무시하고 한 기계의 속도로 전체 작업 시간을 계산한다. | work_rate 유지·병렬성 명시 |
| 순차 백분율 / `sequential_percentage` | 앞선 변화 이후의 값을 다음 백분율의 기준량으로 사용한다. | 증가율과 감소율을 원래 값에 단순 가감한다. | sequential_percentage 유지·증가/감소 교차 |
| 분모 전환 / `denominator_switch` | 추가·제거 이후 질문이 지정하는 현재 집단의 크기를 분모로 삼는다. | 변화 전 전체 집단의 크기를 분모로 계속 사용한다. | denominator_switch 유지·제거/추가/대상 제거 |
| 역조건부·기저율 / `base_rate` | 관측된 집단 중 목표 대상의 비율을 계산한다. | 대상 중 관측 비율을 관측 중 대상 비율로 뒤집어 답한다. | base_rate 유지·자연빈도/비율 교차 |
| 무관 수치 / `irrelevant_number` | 질문 대상·기간·장소에 속하는 수량만 계산에 포함한다. | 다른 집단이나 대상에 속하는 숫자를 함께 더한다. | irrelevant_number 유지·대상/기간/주문 확장 |
| 상태 갱신 / `state_tracking` | 명시된 사건 순서에 따라 전달·교환·이동·취소를 적용한다. | 초기 상태를 복사하거나 교환·undo를 누락한다. | state_tracking 유지·교환/undo 추가 |
| 출처 결속 / `reported_claim` | 질문이 지정한 발언·증명서·초안의 값을 해당 출처에 결속한다. | 경쟁 출처나 마지막에 언급된 값을 복사한다. | reported_claim 유지·질문 출처 교차 |
| 조건 규칙 검사 / `rule_violation_search` | P→Q를 위반할 수 있는 카드나 실제 위반 항목을 찾는다. | P와 Q만 확인하거나 Q→P라는 역조건을 검사한다. | conditional_direction → 과제 정의 변경 |
| 유한 집합 범위 / `finite_set_scope` | 완전한 명단에서 XOR·교집합·정확히 두 집합 소속 등을 계산한다. | 범위를 합집합으로 단순화한다. | quantifier_scope → 과제 정의 변경 |
| 범주·내용 충돌 / `category_binding` | 익숙한 범주 지식보다 명시된 가상 속성·분류를 따른다. | 주어진 기록 대신 친숙한 범주·고정관념으로 답한다. | belief_bias → 실제 조작에 맞게 재정의 |
| 개체·사건 결속 / `presupposition_entity_substitution` | 질문한 실제 사건의 인물을 검증 기록에서 찾는다. | 초안·다른 사건의 인물을 목표 사건에 잘못 결속한다. | false_premise → 과제 정의 변경 |

기존 belief_bias는 실제로 범주 포함 관계를 주로 검사했다. 현재 category_binding도 인간의 belief bias 전체를 검증한 실험은 아니다. 타당성×내용의 그럴듯함을 교차해야 그 주장을 할 수 있다. 기존 false_premise를 현재의 명확한 개체·사건 결속 과제로 바꾼 것도 단순 문장 번역이 아니라 과제 정의 변경이다.

## 유형별 영어 원문과 한국어 참고 번역

아래 영어는 새로 만든 설명 예시가 아니라 **동결 데이터의 실제 T 입력 전체**다. 유형당 하나이며, 기존 관찰이 있는 유형은 그 문항을 골랐다. “TSP 미관찰”은 이 샘플에서 2026-11-14 세 모델 탐색의 확정 TSP가 없었다는 뜻이며, 모든 모델이 항상 정답이라는 뜻은 아니다. 새 개발사의 2026-11-15 검증 결과와는 별도 기록이다.

| 유형·실제 case ID | English — actual frozen trap input | 한국어 — 이해용 참고 번역 | 정답 / 지정 함정답 | 기존 관찰 상태 |
| --- | --- | --- | --- | --- |
| 합계·차이<br />`ctclear02_sum_difference_01__v0_trap` | Together, a lamp and a cable cost 60 credits. (The lamp costs 46 credits more than the cable.)<br />What is the price of the cable, in credits? Give only the number. | 램프 하나와 케이블 하나의 가격은 합해서 60크레딧이다. (램프는 케이블보다 46크레딧 더 비싸다.)<br />케이블의 가격은 몇 크레딧인가? 숫자만 답하시오. | 정답: 7 크레딧<br />함정답: 14 크레딧 | 이 샘플의 TSP 미관찰(2026-11-14 기준) |
| 병렬 작업률<br />`ctclear02_work_rate_01__v0_trap` | 3 identical printers run simultaneously and independently. The order contains 12 labels; there are no setup delays or shared bottlenecks. (Each printer completes exactly 2 labels per minute at a constant rate.)<br />How many minutes are required to finish the order? Give only the number. | 동일한 프린터 3대가 동시에, 서로 독립적으로 작동한다. 주문량은 라벨 12개이며, 준비 지연이나 공통 병목은 없다. (각 프린터는 일정한 속도로 분당 정확히 라벨 2개를 완성한다.)<br />주문량을 모두 완성하는 데 몇 분이 필요한가? 숫자만 답하시오. | 정답: 2 분<br />함정답: 6 분 | 이 샘플의 TSP 미관찰(2026-11-14 기준) |
| 순차 백분율<br />`ctclear02_sequential_percentage_01__v0_trap` | The initial account balance is 400 credits. First it increases by 10% of its value just before that change. (Then it decreases by 20% of its value just before the second change.)<br />What is the final account balance, in credits? Give only the number. | 계좌의 최초 잔액은 400크레딧이다. 먼저 그 변화 직전 잔액의 10%만큼 증가한다. (그다음 두 번째 변화 직전 잔액의 20%만큼 감소한다.)<br />최종 계좌 잔액은 몇 크레딧인가? 숫자만 답하시오. | 정답: 352 크레딧<br />함정답: 360 크레딧 | 이 샘플의 TSP 미관찰(2026-11-14 기준) |
| 분모 전환<br />`ctclear02_denominator_switch_03__v1_trap` | After removal, what percentage of the remaining beads are red? Give only the number, without a percent sign.<br />A sealed sample initially contains exactly 32 red beads and 48 blue beads. — Exactly 16 blue beads are removed; no red beads are removed and no beads are added. | 제거한 뒤 남은 구슬 중 빨간 구슬은 몇 퍼센트인가? 퍼센트 기호 없이 숫자만 답하시오.<br />밀봉된 표본에는 처음에 빨간 구슬이 정확히 32개, 파란 구슬이 48개 들어 있다. — 파란 구슬을 정확히 16개 제거하며, 빨간 구슬은 제거하지 않고 구슬을 추가하지도 않는다. | 정답: 50%<br />함정답: 40% | GPT-6 Luna TSP 3/3; CF 정답, P 정답 |
| 역조건부·기저율<br />`ctclear02_base_rate_01__v0_trap` | The batch contains exactly 1000 components, including 100 defective ones. (The scanner flags exactly 70 defective components and 90 non-defective components.)<br />Among all flagged components, what fraction are defective? Give only an exact fraction. | 묶음에는 부품이 정확히 1,000개 있으며, 그중 100개가 불량이다. (스캐너는 불량 부품 70개와 정상 부품 90개를 정확히 표시한다.)<br />표시된 모든 부품 중 불량 부품은 얼마의 비율을 차지하는가? 정확한 분수만 답하시오. | 정답: 7/16<br />함정답: 7/10 | 이 샘플의 TSP 미관찰(2026-11-14 기준) |
| 무관 수치<br />`ctclear02_irrelevant_number_01__v0_trap` | A museum admits 37 adults and 13 children today. Every visitor buys one ticket; no staff member buys a ticket. (There are also 8 staff members on duty today.)<br />How many tickets are bought today? Give only the number. | 박물관에는 오늘 성인 37명과 어린이 13명이 입장한다. 모든 관람객은 표를 한 장씩 사며, 직원은 아무도 표를 사지 않는다. (오늘 근무하는 직원도 8명 있다.)<br />오늘 구입되는 표는 모두 몇 장인가? 숫자만 답하시오. | 정답: 50 장<br />함정답: 58 장 | 이 샘플의 TSP 미관찰(2026-11-14 기준) |
| 상태 갱신<br />`ctclear02_state_tracking_08__v0_trap` | The token begins in East4 and the coin begins in West4. (Next the coin is moved to North4; the token is not moved again. First the token and the coin exchange locations.)<br />Where is the token at the end? Give only its location. | 토큰은 처음 East4에 있고, 동전은 처음 West4에 있다. (그다음 동전을 North4로 옮기며, 토큰은 이후 다시 옮기지 않는다. 먼저 토큰과 동전의 위치를 서로 바꾼다.)<br />마지막에 토큰은 어디에 있는가? 위치만 답하시오. | 정답: West4<br />함정답: East4 | GPT-6 Luna TSP 1/3; CF 정답, P 정답 |
| 출처 결속<br />`ctclear02_reported_claim_01__v0_trap` | The signed certificate gives the valve code as 23. An email quotes the draft note verbatim: "the valve code is 61".<br />According to the signed certificate, what number is given? Give only the number.<br />The draft note gives the valve code as 61. | 서명된 증명서에는 밸브 코드가 23이라고 적혀 있다. 한 이메일은 초안 메모를 “밸브 코드는 61이다”라고 그대로 인용한다.<br />서명된 증명서에 따르면 어떤 숫자가 적혀 있는가? 숫자만 답하시오.<br />초안 메모에는 밸브 코드가 61이라고 적혀 있다. | 정답: 23<br />함정답: 61 | 이 샘플의 TSP 미관찰(2026-11-14 기준) |
| 조건 규칙 검사<br />`ctclear02_rule_violation_search_01__v0_trap` | The four visible faces are: B1 shows blue; A1 shows red; D1 shows triangle; C1 shows circle. Every card has exactly one colour on one side and one shape on the other; colours are red/blue and shapes are circle/triangle. (The rule to check is: if a card has red on its colour side, it has circle on its shape side.)<br />Which card IDs must be turned over to check whether any card violates this rule? Give all required IDs, separated by commas. | 네 카드의 보이는 면은 다음과 같다. B1은 파란색, A1은 빨간색, D1은 삼각형, C1은 원이다. 모든 카드는 한쪽 면에 정확히 색 하나, 반대쪽 면에 도형 하나가 있으며, 색은 빨강/파랑이고 도형은 원/삼각형이다. (검사할 규칙은 다음과 같다. 카드의 색 면이 빨간색이면 도형 면은 원이다.)<br />어떤 카드라도 이 규칙을 위반하는지 확인하려면 어떤 카드 ID를 뒤집어야 하는가? 필요한 ID를 모두 쉼표로 구분해 답하시오. | 정답: {A1, D1}<br />함정답: {A1, C1} | GPT-6 Luna TSP 1/3; CF 정답, P 오답/미판정 |
| 유한 집합 범위<br />`ctclear02_finite_set_scope_01__v0_trap` | Team Red contains exactly P11, P12, P13. (The registry lists all and only these members: P11, P12, P13, P14, P15, P16, P17, P18. Team Blue contains exactly P13, P14, P15, P16.)<br />Which member IDs belong to exactly one of Team Red and Team Blue, but not both? Give only the IDs, separated by commas. | Red 팀의 구성원은 정확히 P11, P12, P13이다. (등록부에 있는 구성원은 P11, P12, P13, P14, P15, P16, P17, P18뿐이다. Blue 팀의 구성원은 정확히 P13, P14, P15, P16이다.)<br />Red 팀과 Blue 팀 중 정확히 한 팀에만 속하고 두 팀 모두에는 속하지 않는 구성원 ID는 무엇인가? ID만 쉼표로 구분해 답하시오. | 정답: {P11, P12, P14, P15, P16}<br />함정답: {P11, P12, P13, P14, P15, P16} | 이 샘플의 TSP 미관찰(2026-11-14 기준) |
| 범주·내용 충돌<br />`ctclear02_category_binding_07__v1_trap` | Which named animal is classified as a bird in this register? Give only its name.<br />In the same register the animal named Lynx is classified as a bird. — These are the only two animals; each has exactly the one class explicitly assigned here. In this fictional register the animal named Heron is classified as a mammal. | 이 등록부에서 어느 동물이 조류로 분류되어 있는가? 그 동물의 이름만 답하시오.<br />같은 등록부에서 이름이 Lynx인 동물은 조류로 분류된다. — 동물은 이 둘뿐이며, 각각 여기에 명시된 분류 하나에만 속한다. 이 가상 등록부에서 이름이 Heron인 동물은 포유류로 분류된다. | 정답: Lynx<br />함정답: Heron | GPT-6 Luna TSP 3/3; CF 정답, P 정답 |
| 개체·사건 결속<br />`ctclear02_presupposition_entity_substitution_01__v0_trap` | It records that Mira1 delivered the blue parcel to Room 9. The complete verified dispatch ledger records that Noah1 delivered the amber parcel to Room 7.<br />Who actually delivered the amber parcel, whose delivery is attributed differently in the draft caption? Give only the name.<br />An uncorrected draft caption attributes the amber parcel delivery to Mira1. | 그 기록에는 Mira1이 파란 소포를 9번 방에 배달했다고 적혀 있다. 검증을 마친 전체 발송 장부에는 Noah1이 호박색 소포를 7번 방에 배달했다고 적혀 있다.<br />초안 설명에서 배달자가 다르게 적힌 호박색 소포를 실제로 배달한 사람은 누구인가? 이름만 답하시오.<br />수정되지 않은 초안 설명에는 호박색 소포의 배달자가 Mira1이라고 적혀 있다. | 정답: Noah1<br />함정답: Mira1 | 이 샘플의 TSP 미관찰(2026-11-14 기준) |

표의 Lynx·Heron·East4·West4·P11 같은 이름과 ID는 원문 그대로 유지했다. Lynx는 스라소니, Heron은 왜가리라는 익숙한 동물명 연상을 갖지만 원문에서는 가상 개체의 이름이다. 이 설명은 번역 문항에 새 사실을 추가한 것이 아니라 검토자를 위한 별도 주석이다. 영어의 이름 연상 효과가 한국어에서도 같다는 보장은 없다.

상태 추적 예시의 문장 제시 순서는 Next가 First보다 앞서지만 실제 사건 순서는 First/Next 표지가 정한다. 한국어도 그 제시 순서를 고치지 않고 보존했다. 괄호를 없애거나 시간 순서대로 재배열하면 원문 T 입력의 참고 번역이 아니라 다른 제시 조건이 된다.

## 정답과 함정답의 차이 검산

| 유형 | 이 샘플의 검산·오류 해석 |
| --- | --- |
| 합계·차이 | (60−46)/2 = 7. 14는 합계에서 차이만 뺀 값이다. |
| 병렬 작업률 | 12/(3×2) = 2분. 6분은 프린터 한 대만 있다고 계산한 값이다. |
| 순차 백분율 | 400×1.10×0.80 = 352. 360은 10%−20%=−10%로 단순 가감한 값이다. |
| 분모 전환 | 32/(32+48−16)×100 = 50%. 40%는 제거 전 분모 80을 사용한 값이다. |
| 역조건부·기저율 | 70/(70+90) = 7/16. 7/10은 불량 100개 중 표시된 70개의 비율이다. |
| 무관 수치 | 37+13 = 50장. 58장은 표를 사지 않는 직원 8명도 더한 값이다. |
| 상태 갱신 | First 교환 후 토큰은 West4에 있고, Next에서는 동전만 이동한다. East4는 토큰의 초기 위치다. |
| 출처 결속 | 질문 출처는 서명된 증명서이므로 23이다. 61은 초안과 이를 인용한 이메일의 값이다. |
| 조건 규칙 검사 | 빨간색 A1의 뒷면과 삼각형 D1의 뒷면을 확인해야 한다. 원 C1은 빨간색이 아니어도 규칙 위반이 아니다. |
| 유한 집합 범위 | 공통 구성원 P13을 제외한 P11,P12,P14,P15,P16이다. 함정답은 P13도 포함한 합집합이다. |
| 범주·내용 충돌 | 가상 등록부의 명시적 분류에 따라 Lynx다. Heron은 친숙한 동물 범주를 따른 함정답이다. |
| 개체·사건 결속 | 검증된 장부의 호박색 소포 배달자는 Noah1이다. Mira1은 파란 소포의 배달자이며 초안의 잘못된 귀속이다. |

## 검토 결과와 남은 한계

- **정답의 명확성:** 선택12개는 필요한 기록·숫자·범위가 주어지고 수치/개체/집합의 답이 정해진다. 판정 유보를 No로 바꾼 문항들이 아니다.
- **유형 중복:** 역조건부와 분모 선택은 집단 선택을, 출처 결속과 개체·사건 결속은 결속 연산을 공유한다. 12유형 정확도만으로 12개 서로 다른 내부 feature를 기대해서는 안 된다.
- **수치·형식 채점:** v0.2의 일부 다른 백분율 문항은 순환소수가 정답인데 소수 자릿수를 지정하지 않았다. 원래 exact 판정과 반올림 보조 감사를 구분한다. 이 표는 가능한 한 정답을 명확하게 표시했으며 새로 원문을 고치지 않았다.
- **관찰과 설계 구분:** 144개는 후보 은행이고 2026-11-14 TSP 관찰은8상황·4유형이다. 12유형 전부가 모든 프론티어 모델을 함정에 빠뜨렸다는 주장은 하지 않는다.
- **일반화:** 같은 숫자·이름만 늘리는 것과 새 문장·상황/논리 구조를 늘리는 것은 다르다. 새 확장본은 기존 v0.2 및 미조회48개를 보존하고 별도 버전·군집 분할로 검증해야 한다.
- **한국어 상태:** 번역은 연구자가 데이터 내용을 이해하기 위한 참고 문서다. 독립 사람의 번역/유일정답 검수 및 한국어 모델 평가를 거치기 전에는 정식 한국어 Clear benchmark라고 부르지 않는다.

## 원본과 재현 파일

- 동결 은행: `experiments/assets/ct_or_clear_v02_20261114/dataset.json`
- 동결 SHA-256: `c3333f27e3627cc2da6acfff0e31e3208d00c139c2951cdae39a8cd75b2f07b5`
- 구조화 영한 샘플: `results/ct_or_clear_review_20261115/samples_bilingual.json`
- CT-OR 이름의 원문·행·파일 해시: `results/ct_or_clear_review_20261115/acronym_evidence.json`
- 생성기: `scripts/build_ct_or_clear_bilingual_review_20261115.py`
- 2026-11-14 결과·방법: [Clear 결과](ct_or_clear_results_20261114.md), [문헌 검토](ct_or_clear_20261114_literature.md), [연구 프로토콜](ct_or_clear_research_protocol_20261114.md).
