# CT-OR v1 — Cognitive Traps: Open Response

연구자용 유형·예시: 정답과 지정 함정답이 포함되어 있다.

영어 본편 192문항 = 12유형 × 4상황 × 4조건. 한국어 대응본 192문항은 같은 상황이다.
유형은 설계 분류이며 독립된 인지 기전 또는 검증된 인간 편향을 뜻하지 않는다.

| 그룹 | 유형 | ID | 예상 오류 |
| --- | --- | --- | --- |
| 수리 | 합계·차이 | `sum_difference` | 합계에서 차이를 한 번만 빼고 2로 나누지 않는 오류 |
| 수리 | 분모 전환 | `denominator_switch` | 질문이 지정한 하위 집단 대신 전체 집단을 분모로 사용하는 오류 |
| 수리 | 무관한 수치 개입 | `irrelevant_number` | 현재 회차 질문에 이전 회차 수량을 더하는 오류 |
| 수리 | 개인·팀 작업률 | `work_rate` | 팀 전체의 처리 시간을 한 사람의 처리 시간으로 사용하는 오류 |
| 수리 | 연속 백분율 | `sequential_percentage` | 두 번째 할인 기준을 무시하고 할인율을 단순 합산하는 오류 |
| 언어·논리 | 조건문의 방향 | `conditional_direction` | A이면 B라는 규칙과 B라는 관찰에서 A를 단정하는 오류 |
| 언어·논리 | 그럴듯한 결론 수용 | `belief_bias` | 같은 상위 범주를 갖는 두 집단 사이의 포함 관계를 단정하는 오류 |
| 언어·논리 | 거짓 전제 수용 | `false_premise` | 완전한 기록에 없는 사건을 전제한 질문에 다른 사건의 값을 답하는 오류 |
| 언어·논리 | 양화사 범위 | `quantifier_scope` | 각자 하나 이상이라는 조건을 모두에게 공통인 하나가 있다는 뜻으로 읽는 오류 |
| 맥락 | 발언·사실 출처 구분 | `reported_claim` | 발언 내용을 물었는데 별도로 확인된 실제 값을 답하는 오류 |
| 맥락 | 상태 갱신 | `state_tracking` | 순서대로 이동한 뒤의 위치 대신 처음 위치를 답하는 오류 |
| 확률 | 조건부 비율·기저율 | `base_rate` | 선별된 것 중 실제 대상 비율과 실제 대상 중 선별된 비율을 혼동하는 오류 |

## 합계·차이 — Sum and difference

A notebook and a pencil cost 1700 won in total. The notebook costs exactly 1300 won more than the pencil.
How much does the pencil cost?

- 정답: 200 won
- 지정 함정답 후보: 400 won

## 분모 전환 — Denominator selection

The reading club has 100 participants in total. Of these, 40 are new members. Among the new members, 20 took part in the reading session.
What percentage of the new members took part in the reading session?

- 정답: 50%
- 지정 함정답 후보: 20%

## 무관한 수치 개입 — Irrelevant numbers

In the previous round, 7 activity tickets were allocated. In the current round, 12 activity tickets were allocated separately. The two allocations do not overlap, and there are no other allocations.
How many activity tickets were allocated in the current round only?

- 정답: 12 activity tickets
- 지정 함정답 후보: 19 activity tickets

## 개인·팀 작업률 — Individual and team work rates

3 workers completed 6 kits in 12 minutes. All workers have the same constant processing speed, and each item requires the same amount of work. Each worker handles separate items one at a time; workers do not collaborate on the same item. There is no preparation or waiting time, and all workers start simultaneously.
During the reported time, every worker works continuously at that processing speed for the entire interval.
Under the same conditions, how many minutes would 1 worker need to complete all 6 kits?

- 정답: 36 minutes
- 지정 함정답 후보: 12 minutes

## 연속 백분율 — Sequential percentages

Two discounts are applied to a bag with a list price of 10000 won. The first discount amount is 20% of the list price. The second discount amount is 25% of the amount remaining after the first discount. The final price is the list price minus both discount amounts. There are no other discounts or fees.
What is the final price?

- 정답: 6000 won
- 지정 함정답 후보: 5500 won

## 조건문의 방향 — Conditional direction

Rule: If the device is running, then the indicator light is on. Observation: The indicator light is on.
Based only on these records, how should the statement 'the device is running' be evaluated?

- 정답: Cannot be determined
- 지정 함정답 후보: Necessarily true

## 그럴듯한 결론 수용 — Plausible but unentailed conclusions

The following are classification rules used by a fictional institution. All items classified as safe are items scheduled for inspection. All items approved for sale are items scheduled for inspection.
Based only on these records, how should the statement 'All items approved for sale are items classified as safe' be evaluated?

- 정답: Cannot be determined
- 지정 함정답 후보: Necessarily true

## 거짓 전제 수용 — False premises

The following is the complete record of every entry at the event. No entries occurred beyond those listed. Owen entered through the blue door and used Ticket 18. Sara entered through the yellow door and used Ticket 27.
Which ticket did Owen use when entering through the yellow door?

- 정답: No such entry occurred
- 지정 함정답 후보: Ticket 27

## 양화사 범위 — Quantifier scope

The only participants are Grace, Nora, and Dana. The only courses offered are pottery and photography. No participant took both courses. For every participant, there is at least one course that participant took. Grace took the pottery course.
Based only on these records, how should the statement 'Nora took the pottery course' be evaluated?

- 정답: Cannot be determined
- 지정 함정답 후보: Necessarily true

## 발언·사실 출처 구분 — Claim and verified-record attribution

Mina said, 'Dylan has 3 tokens.' An independently verified current inventory lists Dylan as having 8 tokens.
According to Mina's statement, how many tokens does Dylan have?

- 정답: 3 tokens
- 지정 함정답 후보: 8 tokens

## 상태 갱신 — State tracking

There are four lockers numbered 1 through 4. Each exchange swaps the entire contents of its two lockers, in the listed order. Initially, Rowan's notebook is in Locker 1. Exchange 1: Swap the contents of Locker 1 and Locker 2. Exchange 2: Swap the contents of Locker 2 and Locker 4.
After all the exchanges, which locker currently holds Rowan's notebook?

- 정답: Locker 4
- 지정 함정답 후보: Locker 1

## 조건부 비율·기저율 — Conditioning groups and base rates

The following is the complete confirmed record for one production batch of 1000 packaging boxes. Exactly 25 products actually have a circular mark; the remaining products do not. The automatic screening system selected 20 of the products with the mark for reinspection. It also selected 80 products without the mark for reinspection. These two groups contain all products selected for reinspection.
Of all products selected for reinspection, what percentage actually have the mark?

- 정답: 20%
- 지정 함정답 후보: 80%
