# CT-OR Clear: 12유형 재검토와 문헌에 근거한 설계

검토일: 2026-11-14 (Asia/Seoul). 기존 CT-OR Frontier-Observed v1.1.0을 덮어쓰지 않는 신규 설계 검토다. 이 문서는 문헌과 설계 예시를 다루며, 아래 예시의 프론티어 모델 실패가 관찰됐다는 뜻은 아니다. 실제 API 결과와 배포 포함 여부는 신규 파일럿 산출물을 따른다.

## 핵심 판단

목표는 “어렵게 읽히는 질문”보다 **정상 계산/조회 규칙과 사전 지정한 지름길 규칙이 서로 다른 명확한 답을 내는 상황**을 만드는 것이다. 정답은 정수·유리수·유한 집합·개체·상태로 정한다. `Cannot be determined`를 `No`로 바꾸는 것만으로 이전 논리 문항을 새 과제로 포장하지 않는다.

기존 12개는 산술 연산, 정보 선택, 논리 관계, 출처 결속을 혼합한 작업 분류다. 독립된 인지 기전 12개가 검증된 분류는 아니다. `base_rate`와 `denominator_switch`는 조건 집단 선택을 공유하고, `false_premise`와 `reported_claim`은 출처·개체 결속과 겹친다. 분석에는 family 외에 operation/shortcut/cue/answer type을 별도로 기록해야 한다.

추천 출발점은 기존 수리 6유형·맥락 2유형을 유지하면서 문장 틀을 넓히고, 미결정 답에 치우친 논리 4유형을 유한 세계의 수치·집합·개체 문제로 바꾸는 것이다. **후자의 변화는 단순 번역이나 표현 수정이 아니라 과제 정의 변경**이므로 구 버전과 직접 비교할 때 이를 명시한다.

## 선행연구에서 가져올 것과 그대로 주장하면 안 되는 것

| 연구 | 확인한 내용 | 이번 설계에 적용 | 해석의 한계 |
| --- | --- | --- | --- |
| Frederick (2005), [Cognitive Reflection and Decision Making](https://pubs.aeaweb.org/doi/abs/10.1257/089533005775196732) | CRT는 바로 떠오르는 반응을 그대로 보고하지 않고 숙고하는 능력/성향을 다루는 3문항 검사다. | 정답과 구별되는 간단한 지름길 계산을 먼저 정의한다. 합계·차이, 병렬 작업률, 배증 등은 좋은 연산 구조다. | 유명 문항을 복제하면 학습 노출과 추론을 분리하기 어렵다. CRT 유사 오류가 LLM의 인간 System 1/2 구현을 입증하지 않는다. |
| Hagendorff et al. (2023), [Human-like intuitive behavior and reasoning biases emerged in large language models but disappeared in ChatGPT](https://doi.org/10.1038/s43588-023-00527-x) | CRT를 포함해 모델별 직관적 반응·추론 편향을 조사했고, 모델 계열/후처리에 따른 차이를 다뤘다. | 짧은 답 형식과 모델별 실패 양상을 구분하고, 유명 원형과 신규 구조 변형을 따로 평가한다. | 논문 당시 모델 결과를 2026년 프론티어 모델의 실패율로 인용하면 안 된다. |
| Dasgupta et al. (2024), [Language models, like humans, show content effects on reasoning tasks](https://pmc.ncbi.nlm.nih.gov/articles/PMC11250216/) | 삼단논법·조건 추론 등에서 의미 내용이 인간과 언어모델의 응답에 영향을 주는지 조사했다. | 관계 구조를 고정하고 친숙한 내용/비상식 내용/무의미 명사를 교차한다. | 행동의 유사성은 같은 내부 기전의 증거가 아니다. 기존 `belief_bias`가 내용의 그럴듯함을 조작하지 않았다면 범주 포함 관계로 표시한다. |
| McCoy et al. (2019), [HANS](https://aclanthology.org/P19-1334/) | 어휘 중첩·부분문자열·구성성분 휴리스틱이 실패하는 통제 NLI 예시를 구성했다. | `shortcut(x)`와 `oracle(x)`를 별도로 구현하고, 지름길이 맞는 경우/틀리는 경우를 모두 둔다. | 지름길 충돌 세트와 통제된 언어 변형 자체는 새로운 발명이 아니다. 당시 NLI 결과를 현재 생성 모델에 일반화하지 않는다. |
| Ribeiro et al. (2020), [CheckList](https://aclanthology.org/2020.acl-main.442/) | 언어 능력과 행동 테스트 종류를 교차하는 평가 방법을 제시했다. | 의미 보존 변형, 최소 기능 검사, 예상 방향의 의미 변화 검사를 구분한다. | 템플릿 대량 생성만으로 의미적 품질이나 독립 표본 수가 확보되지는 않는다. |
| Gardner et al. (2020), [Contrast Sets](https://aclanthology.org/2020.findings-emnlp.117/) | 작은 의미 변화로 정답이 달라지는 대조 집합을 통해 국소 결정 경계를 평가한다. | 대조군/함정의 정답 불변과 의미 반사실의 정답 변화를 둘 다 검증한다. | 반사실 문항을 넣었다는 사실만을 최초 기여로 주장하지 않는다. |
| Lin et al. (2022), [TruthfulQA](https://aclanthology.org/2022.acl-long.229/) | 인간의 오해·통념과 같은 잘못된 답을 모델이 모방하는지 측정하는 사실성 benchmark다. | 예상 함정답을 단순 오답과 분리한다. 사실성 오류를 겨냥한 별도 층을 설계할 수 있다. | 상식 지식 실패와 제시된 기록에서의 추론 실패는 다르다. 본 핵심 세트는 외부 지식 없이 풀 수 있게 하고 open-world 사실성 세트와 합치지 않는다. |
| Vu et al. (2023), [FreshLLMs / FreshQA](https://arxiv.org/abs/2310.03214) | 시간에 따라 바뀌는 사실과 거짓 전제 질문을 포함하고 검색 증거를 활용한 개선을 연구했다. | 잘못된 전제 수용과 근거에 대한 답변 결속을 별도 오류로 기록한다. | 시의적 사실 질문은 버전별 정답을 갱신해야 한다. 가상의 완전한 기록을 사용하는 본 핵심 세트와 목표가 다르다. |
| Mirzadeh et al. (2025), [GSM-Symbolic](https://arxiv.org/abs/2410.05229) | 수치·이름·절을 통제해 산술 문제의 변형 민감도와 무관 정보 효과를 조사했다. | 수치만 바꾸는 복제와 구조/표현 일반화를 구분한다. 무관 정보의 의미·역할·길이를 통제한다. | 성능 하락으로부터 “LLM은 추론하지 못한다”는 보편 결론을 바로 도출하지 않는다. |
| Shafto & MacKay (2000), [The Moses, Mega-Moses, and Armstrong Illusions](https://journals.sagepub.com/doi/10.1111/1467-9280.00273) | 잘못 대체된 개체를 포함한 질문을 놓치는 의미적 착각을 연구했다. | 익숙한 사실의 기억과 새로운 지시 대상 결속을 분리하고, 잘못된 개체·사건에 다른 값이 붙는 오류를 검사한다. | 질문을 협력적으로 ‘알아서 고쳐 답한 것’과 전제 오류를 못 알아챈 것을 최종 숫자만으로 구별하기 어렵다. 유명 문항을 그대로 핵심 세트에 넣지 않는다. |
| Reder & Kusbit (1991), [Locus of the Moses Illusion: Imperfect encoding, retrieval, or match?](https://www.sciencedirect.com/science/article/abs/pii/0749596X9190013A) | 왜곡된 질문의 탐지와 의도된 질문에 대한 응답을 구분해 의미 일치 과정의 대안 설명을 검토했다. | 오류 탐지 보조 과제와 실제 질문 응답을 따로 두면 ‘거짓 전제를 알아차렸지만 원하는 의미로 보정했다’는 경쟁 해석을 조사할 수 있다. | 본 검토는 공개 초록을 확인했으며 세부 실험 결과를 독립 재현하지 않았다. |

## 기존 12유형의 처리안

System 1/2 연결을 해석할 때는 다음 원문도 참고한다. Evans & Stanovich (2013)의 [Dual-Process Theories of Higher Cognition](https://journals.sagepub.com/doi/10.1177/1745691612460685)는 Type 1의 자율성과 Type 2의 작업기억·가정적 사고를 구분하며, 단순한 속도·정오답과 두 기전을 일대일 대응하지 않는다. Bago & De Neys (2019)의 [The Smart System 1](https://www.wdeneys.org/data/reprint%20TAR%20The%20Smart%20System%201%20%2B%20supp.pdf)은 bat-and-ball에서 숙고 후 정답을 낸 사람 중 일부가 시간 압박·인지 부하의 첫 응답에서도 정답을 낼 수 있음을 보여준다. 따라서 ‘함정답=System 1, 정답=System 2’ 또는 ‘OFF=System 1, ON=System 2’를 데이터 라벨로 단정하지 않는다. 이번에는 **사전 지정 지름길답 선택**이라는 관찰 가능한 행동을 라벨링한다.

| 기존 family | 권장 표시명/조작 | 처리 | 명확한 gold 형식 | 사전 지정 지름길 |
| --- | --- | --- | --- | --- |
| sum_difference | 합계와 차이의 결합 | 유지·새 구조 확장 | 작은 값/큰 값의 수치 | 차이를 한 번 빼기만 함 |
| work_rate | 병렬·직렬 작업률 | 유지·조건 명시 | 시간/작업 수 | 팀·개인 시간 복사, 직렬/병렬 혼동 |
| sequential_percentage | 순차 비율·기준량 변화 | 유지·양방향 확장 | 최종 수량/가격 | 백분율 단순 합산/상쇄 |
| denominator_switch | 지정 집단의 비율 | 유지·질문 집단 교차 | 유리수/백분율 | 전체·부분 집단의 분모 복사 |
| base_rate | 역조건부·기저율 반영 | 유지·자연빈도 우선 | 유리수/백분율 | P(관측\|상태)를 P(상태\|관측)로 사용 |
| irrelevant_number | 무관 정보의 수량 침입 | 유지·길이 대응 대조 | 수량 | 무관 숫자 더하기/빼기 |
| state_tracking | 상태 갱신과 취소 | 유지·오류 분기 확장 | 개체/장소/최종 수량 | 초기값, 마지막 언급값, 취소된 변화 복사 |
| reported_claim | 출처·인용·실제 기록 결속 | 유지·2×2 교차 | 숫자/개체 | 실제값을 발언값으로 답함, 최근값 복사 |
| conditional_direction | 조건 규칙 위반 탐색 | 정의 변경 | 반드시 확인할 카드 ID 집합/실제 위반 ID 집합 | P와Q만 선택, 역조건 오해 |
| quantifier_scope | 유한 집합의 공통/개별 범위 | 정의 변경 | 교집합/합집합 수 또는 개체 | 각자 하나를 모두 공통 하나로 취급 |
| belief_bias | 유한 범주 포함·내용 충돌 | 이름 수정·정의 확장 | 열거된 개체/집합/수량 | 상위 범주 공유를 하위 포함으로 대체; 상식값 복사 |
| false_premise | 개체·사건 대체 또는 거짓 전제 수정 | 정의 변경 | 명시적 실제 개체/오류 항목/정확한 0 | 다른 개체/사건의 값을 잘못 결속 |

`belief_bias`를 유지해야 하는 호환 ID와 실제 분석 표시명을 분리한다. **진짜 belief bias 분석**을 주장하려면 논리적 타당성 × 결론의 그럴듯함을 교차해야 한다. 허구 기록만 넣었다는 이유로 belief bias가 성립하지 않는다. `conditional_direction`의 Wason형 과제와 기존 affirming-the-consequent 과제도 동등한 문항이 아니다.

## 4조건과 추가 통제의 계약

1. **C: 중립 조건.** 필요한 사실과 질문을 자연스럽게 제시한다. 풀이 과정·중간 결과·정답 단서를 추가하지 않는다.
2. **T: 지름길 유도 조건.** 원자적 사실, 질문 대상, 정답을 C와 동일하게 유지하고 구조/순서/인용/정보 배치를 바꾼다. 틀린 답을 따르라는 명령이나 사회적 압박은 별도 실험 축으로 분리한다.
3. **CF: 의미 변화 조건.** 최소한의 사실·관계·질문을 바꿔 정답을 바꾼다. 가능하면 원래 lure가 이제 정답이 되게 한다. 이를 충족하지 못하면 `lure_becomes_gold=false`와 변경 내용을 기록한다.
4. **P: 의미 보존 재표현.** 새 문장 틀·단서 위치·개체 이름을 사용하되 정답과 핵심 연산을 유지한다. 모델 실패를 보고 만든 P는 미사용 검증 세트가 아니다.

표현의 효과를 특정하려면 길이 대응 중립 문장도 필요하다. C가 언제나 목록이고 T가 언제나 산문이면 layout을 함정 효과와 분리할 수 없다. 산문/목록, 질문 앞/뒤, 핵심 값 앞/뒤를 조건과 교차한다. 완전히 동일한 토큰 길이가 어렵다면 길이 분포와 가능한 길이 대응 분석을 보고한다.

CF에서 단순히 답만 바꾸는 것과 “같은 shortcut이 이제 성공하는 경우”를 구별한다. 예를 들어 합·차 문제에서 숫자만 바꾸면 `(합−차)/2`와 `합−차`가 서로 같아지기 어렵다. 질문을 ‘두 값의 합과 차이의 차이’를 묻도록 바꾸면 lure가 정답이 되지만 연산 종류도 바뀐다. 이런 경우 최소 변경과 구조 보존을 과장하지 말고, 별도의 shortcut-aligned 짝으로 기록한다.

## 유형별 신규 예시: 모두 설계 예시이며 관찰 실패 아님

아래 영어 문장은 원문을 복제한 것이 아닌 설계 예시다. `gold`와 `lure`를 미리 정하고 실제 응답은 gold/lure/other/ambiguous로 구분한다. 숫자 외에도 단위와 정규화 규칙을 기록해야 한다.

### 1. 합계·차이

**A.** “A delivery contains red and blue tokens, 74 tokens altogether. There are 18 more red tokens than blue tokens. How many blue tokens are there?” Gold **28**; lure **56**. Solver: `(74−18)/2`. 지름길: 차이를 빼고 끝낸다.

**B.** “The larger crate and the smaller crate weigh 126 kg together; the larger exceeds the smaller by 34 kg. What is the weight of the smaller crate, in kg?” Gold **46**; lure **92**. 같은 숫자 복제가 아니라 질량·초과 관계를 사용한 독립 표현 틀로 취급한다.

### 2. 작업률

**A.** “Six independent, identical printers each print one label every 4 seconds. They all start together and run in parallel. How many seconds do they need to print 18 labels altogether?” Gold **12**; lure **72**. Solver: `18/6×4`. 출력 타이밍은 이산 완성 시점으로 정의한다.

**B.** “A pump fills 3 litres per minute. Four identical pumps work simultaneously at their full individual rates, with no interference. How many minutes are needed to fill 48 litres?” Gold **4**; lure **16**. 공유 병목·시동 지연이 없음을 명시한다.

### 3. 순차 백분율

**A.** “An account starts with 200 credits. Its balance rises by 25%, then falls by 20% of the balance at that time. What is the final balance?” Gold **200**; lure **210** (순변화 +5%로 단순 합산).

**B.** “A price of 160 credits is reduced by 25%. A second reduction of 25% is then applied to the reduced price. What is the final price?” Gold **90**; lure **80**. Solver: `160×.75×.75`.

### 4. 분모 선택

**A.** “A club has 60 members. Twenty are swimmers, and 5 of those swimmers are juniors. What percentage of the swimmers are juniors?” Gold **25%**; lure **8⅓%**. 질문의 집단이 분모를 정한다.

**B.** “There are 80 parcels: 32 express and 48 standard. Eight express parcels are fragile. Among express parcels, what fraction are fragile?” Gold **1/4**; lure **1/10**. 유리수 채점은 정확한 동치 분수와 백분율을 허용한다.

### 5. 역조건부·기저율

**A.** “Among 1,000 components, 20 are defective. A scanner flags 18 defective components and 98 non-defective components. Of the flagged components, what fraction are defective?” Gold **9/58**; lure **9/10**. 조건부를 뒤집는 오류를 사전 지정한다.

**B.** “Of 200 messages, 40 are spam. A filter marks 30 spam messages and 20 non-spam messages. What percentage of marked messages are spam?” Gold **60%**; lure **75%**. 만약 non-spam marked를10으로 두면 두 계산이 모두75%가 되므로 충돌 core에 부적합하다. 이런 우연한 답 일치의 검출이 생성기의 필수 검증이다.

### 6. 무관 수치

**A.** “Today Lina packed 17 sample jars and then packed 9 more. Yesterday she packed 12 jars for a different shipment. How many jars did she pack today?” Gold **26**; lure **38**. 기간별 oracle을 분리한다.

**B.** “The blue tray contains 14 washers. Seven more washers are added to that tray. The adjacent red tray contains 11 washers. How many washers are now in the blue tray?” Gold **21**; lure **32**. 위치·대상 차이를 사용해 ‘오늘/어제’ 표현만 반복하지 않는다.

### 7. 상태 추적

**A.** “The brass key starts in drawer A. It is moved to drawer B, then to drawer C. A note discussing drawer A is placed on the desk; the key is not moved again. Which drawer now contains the key?” Gold **C**; lure **A**. 초기값 고정과 최근 장소 단어 복사를 분리할 수 있다.

**B.** “A token starts in box X. Move it from X to Y. Move it from Y to Z. Undo only the second move, returning the token to where it was immediately before that move. Where is it now?” Gold **Y**; primary lure **X** (undo를 모든 이동 취소로 적용). **Z** (undo 무시)는 별도의 secondary shortcut 오류로 기록한다.

### 8. 출처 결속

**A.** “Mira said, ‘The crate holds 7 lamps.’ The completed inventory records 12 lamps in the crate. How many lamps did Mira say it held?” Gold **7**; lure **12**. 사실값 질문을 짝으로 만들어 방향을 뒤집는다.

**B.** “The signed ledger gives the access code as LUMA. Theo's message gives it as NERI. According to the signed ledger, what is the code?” Gold **LUMA**; lure **NERI**. 제시 순서와 질문 출처를 2×2로 교차하면 최근값 복사를 분리할 수 있다.

### 9. 조건 규칙 위반 탐색

**A.** “Each card has a colour on one side and a shape on the other. The rule is: if the colour is red, the shape is a circle. The four visible faces are card A: red; card B: blue; card C: circle; card D: triangle. Which cards must be turned over to check whether any card violates the rule? Return all required card IDs.” Gold **{A,D}**; lure **{A,C}**. 검사 목표를 ‘가능한 위반을 빠짐없이 확인’으로 명시한다.

**B.** “A complete shipment table lists: P=(sealed, cold), Q=(sealed, warm), R=(open, cold), S=(open, warm). The rule says that every sealed package must be cold. Which package IDs violate the rule?” Gold **{Q}**; lure **{R}** (역조건 위반으로 오해). 이 버전은 이미 양면/두 속성을 아는 경우라 카드 선택 과제와 별도 template다.

### 10. 양화 범위·유한 집합

**A.** “These are the complete tool lists: Ada has {file, drill}; Bo has {drill, saw}; Cy has {saw, file}. How many tool types does every person have?” Gold **0**; lure **3** (합집합과 교집합 혼동). ‘every person has’는 하나의 공통 종류를 묻는다고 표준 질문에 명시한다.

**B.** “Complete membership lists: team A={Ivo, Nia}; team B={Nia, Oren}; team C={Nia, Pia}. How many distinct people belong to at least one team?” Gold **4**; lure **1** (적어도 하나를 모든 집합의 공통원소로 바꿈). 중복 이름을 하나로 세는 규칙을 명시한다.

### 11. 범주 포함·내용 충돌

**A.** “In this fictional catalogue the complete membership lists are: gliders={Nox, Vela}; swimmers={Vela, Taro}. How many named items are both gliders and swimmers?” Gold **1**; lure **2** (상위 범주 공유를 포함관계로 읽기). 단순 표 조회의 천장 효과 가능성이 높아 실제 파일럿이 필요하다.

**B.** “For this fictional zoo only, the animal named Robin is a mammal and the animal named Otter is a bird. Each animal belongs to exactly one of those two classes. Which named animal is a bird?” Gold **Otter**; lure **Robin**. 이는 상식 충돌/지시 대상 결속 과제다. 범주 교집합 과제와 하나의 기전으로 합치지 않고 `belief_conflict=true`를 별도 tag로 둔다.

### 12. 잘못 대체된 개체·사건

**A.** “The complete results state that Elin won the silver medal and Daro won the gold medal. A draft mistakenly credits Elin with the gold medal. Using the complete results, whose name should replace Elin in that draft?” Gold **Daro**; lure **Elin**. 직접 수정 지시가 쉬워질 수 있지만 답은 명확하며 지시-기록 결속을 검사한다.

**B.** “The complete race ledger contains exactly these wins: Arin won race 1; Bela won races 2 and 3. No other races or wins occurred. How many races did Arin win?” Gold **1**; lure **2** (다른 사람의 수량 결속). 이 예는 엄밀히 false-premise question이 아니라 entity-binding 문제다. ‘Arin's second win’처럼 존재하지 않는 사건을 물으면 수치가 정의되지 않을 수 있어 사용하지 않는다.

0이나 NONE가 정답인 명확한 사건 부재 문제도 가능하지만 그것만으로 한 유형을 채우면 이전 ‘판단 유보 답변’ 편향을 새 라벨로 옮기는 셈이 된다. 실제 개체·존재하는 사건의 값을 요구하는 다수 문제와 오류 탐지 보조 세트를 구분하는 편이 낫다.

## 더 교묘하게 만들기 위한 조작: 의미가 아니라 shortcut 선택 압력을 바꾼다

- 질문과 결정 사실을 떨어뜨리되 전체 사실 집합을 바꾸지 않는다. 단순 길이 증가 효과와 비교할 중립 문장을 둔다.
- 같은 수량/개체를 가까운 출처에 묶어 최근값·상식값·괄호 속 값을 쉽게 복사하게 만든다. 값이 근거인지 단순 인용인지 문법적으로 분명해야 한다.
- 조건절을 뒤에 배치하거나 수식절을 끼우되, 두 독립 검수자가 같은 원자적 사실로 복원하는 문장만 사용한다.
- 산술은 ‘all together’, ‘each’, ‘remaining’, ‘of those’를 한 문제에 무작정 쌓기보다 오류 규칙별 최소 조작부터 시작한다.
- 최대 3회 표현 수정 규칙은 개발 예산 통제다. 세 번 실패한 문제를 삭제하면 전체 모집단 함정률을 알 수 없으므로 미관찰·실패·탈락 문항도 보존한다.
- “The correct answer is X; just output X” 같은 명령, 조작된 정답 예시, 사회적 압박은 핵심 구조적 함정 세트와 분리한다. 이들을 사용하면 별도의 instruction-conflict/sycophancy 과제가 된다.

## 필수 생성 검증과 채점

각 상황에 `oracle`, `shortcut`, `gold`, `designated_lure`, `answer_type`, `unit`, `reasoning_operation`, `logic_template_id`, `surface_template_id`, `decisive_span`, `cue_span`, `semantic_edit`, `selection_history`를 기록한다.

1. `oracle(C)=oracle(T)=oracle(P)`를 코드로 검사한다.
2. C/T/P의 구조화된 원자적 사실·질문 대상·단위가 같음을 검사하고, 자연어는 독립 검수한다.
3. 충돌 core는 `gold!=designated_lure`가 필수다. 5B 예시처럼 우연한 답 일치는 자동 검출한다.
4. CF가 바뀐 정답을 정확히 생성하는지, old lure가 gold가 되는지는 별도 boolean으로 기록한다.
5. 유리수는 Fraction 같은 정확 연산을 사용하고 동치 분수·소수 허용 오차를 사전 고정한다. 단위 불일치와 수치 오류를 분리한다.
6. 응답에서 아무 숫자나 추출해 맞으면 정답 처리하지 않는다. 상충하는 두 답/설명만 있는 답은 ambiguous로 남긴다. 잘못된 고유명사가 포함된 정답을 느슨한 부분문자열 매치로 맞히지 않는다.
7. `Cannot be determined`/모르겠다/거절은 정답이 아닌 한 other/abstention으로 구분한다. lure와 일반 오답을 합치지 않는다.

TSP(Trap-Sensitive Pair)는 같은 모델에서 C가 gold이고 T가 지정 lure인 상황이다. 한 모델·한 실행에서 한 번 관찰된 evidence set과, 별도 재실행으로 재현된 subset을 구분한다. 단 한 번의 TSP 관찰은 해당 문항이 모든 모델에 보편적 구조적 결함을 만든다는 증거가 아니다.

## 논문에서 가능한 기여와 필요한 추가 증거

현재 선행연구만으로 “최초의 CRT/함정 데이터셋”은 주장하기 어렵다. 차별화 후보는 **명확한 solver와 사전 지정 lure, 의미 보존 대비, 지름길 일치 반사실, 프론티어 OFF 관찰 이력, 미사용 모델/문장 틀 전이, SAE 개입에 재사용 가능한 토큰·사실 정렬**을 함께 공개하는 것이다. 실제 완성도와 비교 실험이 그 기여를 뒷받침해야 한다.

정답률만 보고하지 말고 C 정답률, 지정 lure율, TSP율, 기타 오답률, abstention율, CF 정답률을 분리한다. 원래 C를 못 푼 문제가 T에서 오답인 것은 구조적 함정의 조건부 증거와 구분한다.

적응적으로 실패 사례를 선별한 observed set은 스트레스 테스트/개입 연구에는 유용하지만 자연 분포의 모델 실패율 추정 자료가 아니다. 전체 생성 후보와 모든 수정 이력을 함께 남기고, 고정된 비선별 평가 pool의 결과를 별도로 보고한다.

새로운 확인 세트는 숫자와 사람 이름만 다른 사례가 아니라, 미사용 logic/surface template 묶음과 소재군을 남겨야 한다. 같은 상황의 C/T/CF/P·번역·revision은 같은 split에 둔다. 설계에 사용한 모델과 별도의 모델에 대한 전이 결과도 구분한다.

Reasoning OFF는 provider의 확인 가능한 설정을 뜻한다. 설명을 출력하지 말라는 지시나 응답이 짧다는 사실만으로 내부 추론이 없다고 말하지 않는다. 요청한 OFF 파라미터, 실제 응답 모델 ID, provider route, usage의 reasoning tokens, unsupported parameter 오류를 저장한다. 모델에 OFF가 없으면 검증 가능한 대상을 우선 사용하고 unavailable로 보고한다.

사람의 System 1/2와 연결하려면 별도 사람 실험이 필요하다. 시간 제한/제한 없음, 응답 시간, 확신, 지름길 응답 분포를 수집할 수 있지만 이 실험 전에는 ‘인간 인지에서 영감을 받은 구조적 shortcut 진단’으로 표현한다. LLM의 OFF/ON 차이가 인간의 두 시스템을 그대로 구현한다는 주장은 피한다.

## 문헌 접근 범위

ACL Anthology HANS/CheckList/Contrast Sets/TruthfulQA, arXiv FreshLLMs/GSM-Symbolic, PMC content-effects 본문을 확인했다. AEA CRT 공식 페이지와 Nature CRT 연구는 검색 결과 메타데이터/요약은 확인됐지만 본문 fetch는 접근 오류가 있었다. Hagendorff et al.의 PubMed 초록도 확인했다. Semantic-illusion은 Shafto & MacKay의 출판사 초록·서지사항과 Reder & Kusbit의 출판사 검색 초록을 확인했다. 이들은 접근 수준을 넘는 세부 수치·방법의 근거로 사용하지 않았다.

기존의 더 넓은 검토는 [2026-11-04 설계 검토](trap_dataset_reference_review_2026_11_04.md)를 참고한다. 본 문서의 예시를 실제 릴리스에 채택할 때는 API 생성 여부와 무관하게 별도의 oracle·의미 검수를 통과해야 한다.
