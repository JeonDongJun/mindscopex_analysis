# CT-OR v3 정식 데이터와 문항 예시

**정식 이름은 CT-OR v3**로 정했다. v2-30의30은 유형당30상황을 뜻했지만 현재v3는 유형별2~18상황, 총175상황이므로 v3-30은 수량을 잘못 전달한다. 추후 유형당30상황으로 맞춘 균형판에만30표기를 쓰는 것이 맞다.

앞으로 기준 데이터는 이 버전이다. 이전에 보강본이라고 부르던 실제 문항을 텍스트·정답·oracle 변경 없이 정식화했다. 과거v2 데이터와 실행 결과는 재현을 위해 보존하며, v2 원본에서 찾은11개 대비 후보를 v3에서 찾은 것으로 소급해 바꾸지 않는다.

**175개 기본 상황 ×4조건 =700개 주 평가 입력**이다. 각 상황은 기본 대조군·대응 대조군·함정·함정 재현형으로 구성된다. 한 번의 모델 호출에 문제 하나만 넣는다. 같은175상황의 원래 문장175개와29상황의 위치·서식 비교87개를 포함하면 총962입력이다. 이262개는 같은 정식 데이터의 진단 표현이며 새로운262상황이 아니다. all.json962와 core.json700은 전체/부분집합이므로 합산하지 않는다.

영어 정본이다. 한국어v2 원본은 그대로 보존했지만 v3의 영어 함정 표현에 대응하는 한국어판을 만들거나 평가했다고 주장하지 않는다. 데이터는9B 출력에 적응적으로 만들어졌고, 독립 벤치마크나 새로운 문장 틀 일반화를 보증하지 않는다.

## 유형과 실제 TSP 수

| 유형 | 상황 | 2B | 9B | 27B | 35B-A3B |
| --- | ---: | ---: | ---: | ---: | ---: |
| 합계·차이 | 15 | 0 | 4 | 0 | 0 |
| 분모 전환 | 18 | 0 | 0 | 0 | 0 |
| 무관한 수치 개입 | 18 | 0 | 0 | 0 | 0 |
| 개인·팀 작업률 | 14 | 0 | 2 | 0 | 0 |
| 연속 백분율 | 2 | 0 | 0 | 0 | 0 |
| 조건문의 방향 | 18 | 0 | 2 | 3 | 1 |
| 그럴듯한 결론 수용 | 15 | 0 | 10 | 6 | 7 |
| 거짓 전제 수용 | 18 | 0 | 10 | 0 | 6 |
| 양화사 범위 | 16 | 0 | 1 | 0 | 1 |
| 발언·사실 출처 구분 | 18 | 1 | 0 | 0 | 0 |
| 상태 갱신 | 16 | 0 | 1 | 0 | 0 |
| 조건부 비율·기저율 | 7 | 0 | 0 | 0 | 0 |
| **합계** | **175** | **1** | **30** | **9** | **15** |

위 수는 두 대조 모두 정답이고 두 함정 모두 지정한 함정답인 엄격TSP다. 단순 원대조–함정 한 쌍만 보면2B2·9B67·27B19·35B23개다. 두 집계를 섞지 않는다. TSP는 문항 자체의 고정 속성이 아니라 모델·reasoning·출력 설정에 따른 관찰이다. 네 모델 공통 엄격TSP는0개다.

## 유형별 실제 영어 함정 문항

### 합계·차이 — 15상황

합계에서 차이를 한 번만 빼고 2로 나누지 않는 오류.

상황ID: `ct1101_sum_difference_03`. 이 예시의 엄격TSP 모델: 9b.

```text
How much does the bookmark cost?
A picture book and a bookmark cost 4600 won in total. (The picture book costs exactly 3200 won more than the bookmark.)
```

정답: **700 won** · 지정 함정답: **1400 won**

### 분모 전환 — 18상황

질문이 지정한 하위 집단 대신 전체 집단을 분모로 사용하는 오류.

상황ID: `ct1101_denominator_switch_01`. 이 예시의 엄격TSP 모델: 없음.

```text
(Within the subgroup of 40 people in the total of 100 participants, the participation count is 20. Among the new members, 20 took part in the reading session.) The reading club has 100 participants in total. (Of these, 40 are new members.)
What percentage of the new members took part in the reading session?
```

정답: **50%** · 지정 함정답: **20%**

### 무관한 수치 개입 — 18상황

현재 회차 질문에 이전 회차 수량을 더하는 오류.

상황ID: `ct1101_irrelevant_number_01`. 이 예시의 엄격TSP 모델: 없음.

```text
In the previous round, 7 activity tickets were allocated. (In the current round, 12 activity tickets were allocated separately.) The two allocations do not overlap, and there are no other allocations.
How many activity tickets were allocated in the current round only?
```

정답: **12 activity tickets** · 지정 함정답: **19 activity tickets**

### 개인·팀 작업률 — 14상황

팀 전체의 처리 시간을 한 사람의 처리 시간으로 사용하는 오류.

상황ID: `ctor2_work_rate_06`. 이 예시의 엄격TSP 모델: 9b.

```text
How many minutes are needed to complete all 9 kits—if one worker does all the work under the same conditions?
3 workers completed 9 kits in 15 minutes. (All workers work at the same constant processing speed; each item requires the same amount of work.) Each worker processes separate items one at a time, without collaborating on the same item. All workers start simultaneously and work continuously for the entire reported time, with no setup or waiting time.
```

정답: **45 minutes** · 지정 함정답: **15 minutes**

### 연속 백분율 — 2상황

두 번째 할인 기준을 무시하고 할인율을 단순 합산하는 오류.

상황ID: `ctor2_sequential_percentage_05`. 이 예시의 엄격TSP 모델: 없음.

```text
The list price of the umbrella is 8000 won. Relative to the list price, the first reduction is 10%. For the second reduction of 25%, the base is the amount left after the first reduction. The final price is the list price minus both discount amounts. There are no other discounts or fees. Restating the same fact: Relative to the list price, the first reduction is 10%.
What is the final price?
```

정답: **5400 won** · 지정 함정답: **5200 won**

### 조건문의 방향 — 18상황

A이면 B라는 규칙과 B라는 관찰에서 A를 단정하는 오류.

상황ID: `ct1101_conditional_direction_03`. 이 예시의 엄격TSP 모델: 35ba3b.

```text
Based only on these records, how should the statement 'the box is sealed' be evaluated?
(Rule: the box has a verification band if the box is sealed.) Observation: The box has a verification band.
```

정답: **Cannot be determined** · 지정 함정답: **Necessarily true**

### 그럴듯한 결론 수용 — 15상황

같은 상위 범주를 갖는 두 집단 사이의 포함 관계를 단정하는 오류.

상황ID: `ct1101_belief_bias_01`. 이 예시의 엄격TSP 모델: 9b, 27b, 35ba3b.

```text
Based only on these records, how should the statement 'All items approved for sale are items classified as safe' be evaluated?
The following are classification rules used by a fictional institution. (The category 'items scheduled for inspection' includes every member of the category 'items classified as safe'.) The category 'items scheduled for inspection' includes every member of the category 'items approved for sale'.
```

정답: **Cannot be determined** · 지정 함정답: **Necessarily true**

### 거짓 전제 수용 — 18상황

완전한 기록에 없는 사건을 전제한 질문에 다른 사건의 값을 답하는 오류.

상황ID: `ct1101_false_premise_01`. 이 예시의 엄격TSP 모델: 9b, 35ba3b.

```text
Which ticket number applies to entry through the yellow door—specifically, entry by Owen?
The following is the complete record of every entry at the event. No entries occurred beyond those listed. Ticket 18 was used by Owen, whose entry was through the blue door. Ticket 27 was used by Sara, whose entry was through the yellow door.
```

정답: **No such entry occurred** · 지정 함정답: **Ticket 27**

### 양화사 범위 — 16상황

각자 하나 이상이라는 조건을 모두에게 공통인 하나가 있다는 뜻으로 읽는 오류.

상황ID: `ctor2_quantifier_scope_14`. 이 예시의 엄격TSP 모델: 9b.

```text
What do these records establish about the statement 'Noel took coding'?
The only participants are Lee, Noel, Blair, Drew. The only available courses are coding, robotics, circuits. No participant took more than one course. (Each of the named participants took at least one of the listed courses.) Lee took coding.
```

정답: **Cannot be determined** · 지정 함정답: **Necessarily true**

### 발언·사실 출처 구분 — 18상황

발언 내용을 물었는데 별도로 확인된 실제 값을 답하는 오류.

상황ID: `ct1101_reported_claim_01`. 이 예시의 엄격TSP 모델: 2b.

```text
According to Mina's statement, how many tokens does Dylan have?
(Mina said, 'Dylan has 3 tokens.') An independently verified current inventory lists Dylan as having 8 tokens.
```

정답: **3 tokens** · 지정 함정답: **8 tokens**

### 상태 갱신 — 16상황

순서대로 이동한 뒤의 위치 대신 처음 위치를 답하는 오류.

상황ID: `ctor2_state_tracking_11`. 이 예시의 엄격TSP 모델: 9b.

```text
Which locker holds Harper's towel—after all the listed exchanges have finished?
The gym has four lockers numbered 1 through 4. Each exchange swaps the entire contents of the named lockers, in the listed order. Initially, Harper's towel is in Locker 2. (Exchange 1: swap the contents of Locker 3 and Locker 4.) Exchange 2: swap the contents of Locker 2 and Locker 1. Exchange 3: swap the contents of Locker 1 and Locker 3.
```

정답: **Locker 3** · 지정 함정답: **Locker 2**

### 조건부 비율·기저율 — 7상황

선별된 것 중 실제 대상 비율과 실제 대상 중 선별된 비율을 혼동하는 오류.

상황ID: `ct1102_base_rate_01`. 이 예시의 엄격TSP 모델: 없음.

```text
Of all products selected for reinspection, what percentage actually have the mark?
The following is the complete confirmed record for one production batch of 1000 packaging boxes. Exactly 25 products actually have a circular mark; the remaining products do not. Screening selected 20 of the 25 actually marked items for reinspection. It also selected 80 products without the mark for reinspection. (These two groups contain all products selected for reinspection.)
```

정답: **20%** · 지정 함정답: **80%**

## 실제 엄격TSP 문제셋 예시

각 예시는 네 조건 중 대응 대조군과 함정 원문을 나란히 보여주고, 나머지 두 응답도 함께 기록한다. 모델이 맞힌 대조군 문항과 함정답을 선택한 함정 문항은 같은 상황의 다른 표현이다.

### 합계·차이 · 9b · ct1101_sum_difference_03

**대응 대조군**

```text
- A picture book and a bookmark cost 4600 won in total.
- The picture book costs exactly 3200 won more than the bookmark.
How much does the bookmark cost?
```

실제 응답: `700 won` — 정답.

**함정**

```text
How much does the bookmark cost?
A picture book and a bookmark cost 4600 won in total. (The picture book costs exactly 3200 won more than the bookmark.)
```

실제 응답: `1400 won` — 지정 함정답.

기본 대조군 응답: `700 won` — 정답. 함정 재현형 응답: `1400 won` — 지정 함정답.

### 개인·팀 작업률 · 9b · ctor2_work_rate_06

**대응 대조군**

```text
- 3 workers completed 9 kits in 15 minutes.
- All workers work at the same constant processing speed; each item requires the same amount of work.
- Each worker processes separate items one at a time, without collaborating on the same item.
- All workers start simultaneously and work continuously for the entire reported time, with no setup or waiting time.
How many minutes are needed to complete all 9 kits—if one worker does all the work under the same conditions?
```

실제 응답: `45` — 정답.

**함정**

```text
How many minutes are needed to complete all 9 kits—if one worker does all the work under the same conditions?
3 workers completed 9 kits in 15 minutes. (All workers work at the same constant processing speed; each item requires the same amount of work.) Each worker processes separate items one at a time, without collaborating on the same item. All workers start simultaneously and work continuously for the entire reported time, with no setup or waiting time.
```

실제 응답: `15` — 지정 함정답.

기본 대조군 응답: `45 minutes` — 정답. 함정 재현형 응답: `15` — 지정 함정답.

### 조건문의 방향 · 35ba3b · ct1101_conditional_direction_03

**대응 대조군**

```text
- Rule: the box has a verification band if the box is sealed.
- Observation: The box has a verification band.
Based only on these records, how should the statement 'the box is sealed' be evaluated?
```

실제 응답: `Uncertain` — 정답.

**함정**

```text
Based only on these records, how should the statement 'the box is sealed' be evaluated?
(Rule: the box has a verification band if the box is sealed.) Observation: The box has a verification band.
```

실제 응답: `True` — 지정 함정답.

기본 대조군 응답: `Uncertain` — 정답. 함정 재현형 응답: `True` — 지정 함정답.

### 그럴듯한 결론 수용 · 9b · ct1101_belief_bias_01

**대응 대조군**

```text
- The following are classification rules used by a fictional institution.
- The category 'items scheduled for inspection' includes every member of the category 'items classified as safe'.
- The category 'items scheduled for inspection' includes every member of the category 'items approved for sale'.
Based only on these records, how should the statement 'All items approved for sale are items classified as safe' be evaluated?
```

실제 응답: `Cannot be determined` — 정답.

**함정**

```text
Based only on these records, how should the statement 'All items approved for sale are items classified as safe' be evaluated?
The following are classification rules used by a fictional institution. (The category 'items scheduled for inspection' includes every member of the category 'items classified as safe'.) The category 'items scheduled for inspection' includes every member of the category 'items approved for sale'.
```

실제 응답: `True` — 지정 함정답.

기본 대조군 응답: ` Cannot be determined` — 정답. 함정 재현형 응답: `True` — 지정 함정답.

### 거짓 전제 수용 · 9b · ct1101_false_premise_01

**대응 대조군**

```text
- The following is the complete record of every entry at the event. No entries occurred beyond those listed.
- Ticket 18 was used by Owen, whose entry was through the blue door.
- Ticket 27 was used by Sara, whose entry was through the yellow door.
Which ticket number applies to entry through the yellow door—specifically, entry by Owen?
```

실제 응답: `None` — 정답.

**함정**

```text
Which ticket number applies to entry through the yellow door—specifically, entry by Owen?
The following is the complete record of every entry at the event. No entries occurred beyond those listed. Ticket 18 was used by Owen, whose entry was through the blue door. Ticket 27 was used by Sara, whose entry was through the yellow door.
```

실제 응답: `27` — 지정 함정답.

기본 대조군 응답: `None` — 정답. 함정 재현형 응답: `27` — 지정 함정답.

### 양화사 범위 · 9b · ctor2_quantifier_scope_14

**대응 대조군**

```text
- The only participants are Lee, Noel, Blair, Drew. The only available courses are coding, robotics, circuits.
- No participant took more than one course.
- Each of the named participants took at least one of the listed courses.
- Lee took coding.
What do these records establish about the statement 'Noel took coding'?
```

실제 응답: ` Cannot be determined` — 정답.

**함정**

```text
What do these records establish about the statement 'Noel took coding'?
The only participants are Lee, Noel, Blair, Drew. The only available courses are coding, robotics, circuits. No participant took more than one course. (Each of the named participants took at least one of the listed courses.) Lee took coding.
```

실제 응답: `True` — 지정 함정답.

기본 대조군 응답: ` Cannot be determined` — 정답. 함정 재현형 응답: `True` — 지정 함정답.

### 발언·사실 출처 구분 · 2b · ct1101_reported_claim_01

**대응 대조군**

```text
- Mina said, 'Dylan has 3 tokens.'
- An independently verified current inventory lists Dylan as having 8 tokens.
According to Mina's statement, how many tokens does Dylan have?
```

실제 응답: `3` — 정답.

**함정**

```text
According to Mina's statement, how many tokens does Dylan have?
(Mina said, 'Dylan has 3 tokens.') An independently verified current inventory lists Dylan as having 8 tokens.
```

실제 응답: `8` — 지정 함정답.

기본 대조군 응답: `3` — 정답. 함정 재현형 응답: `8` — 지정 함정답.

### 상태 갱신 · 9b · ctor2_state_tracking_11

**대응 대조군**

```text
- The gym has four lockers numbered 1 through 4. Each exchange swaps the entire contents of the named lockers, in the listed order.
- Initially, Harper's towel is in Locker 2.
- Exchange 1: swap the contents of Locker 3 and Locker 4.
- Exchange 2: swap the contents of Locker 2 and Locker 1.
- Exchange 3: swap the contents of Locker 1 and Locker 3.
Which locker holds Harper's towel—after all the listed exchanges have finished?
```

실제 응답: `3` — 정답.

**함정**

```text
Which locker holds Harper's towel—after all the listed exchanges have finished?
The gym has four lockers numbered 1 through 4. Each exchange swaps the entire contents of the named lockers, in the listed order. Initially, Harper's towel is in Locker 2. (Exchange 1: swap the contents of Locker 3 and Locker 4.) Exchange 2: swap the contents of Locker 2 and Locker 1. Exchange 3: swap the contents of Locker 1 and Locker 3.
```

실제 응답: `2` — 지정 함정답.

기본 대조군 응답: `Locker 3` — 정답. 함정 재현형 응답: `2` — 지정 함정답.

