# 추가 확보한 TSP의 실제 문항과 응답

각 유형에서 처음 선정된 상황 하나를 제시한다. C는 원대조군이고 T는 이번에 수정한 함정 문항이다. 정답과 지정 함정답은 문구를 수정하기 전부터 고정했다. 응답은 실제 API 결과를 그대로 옮겼다.

반복값은 최초 TSP가 관찰된 뒤 같은 모델·문구에서 새로 확인한 두 C/T 쌍의 결과다. 최초 관찰만으로 선정한 상황도 데이터에는 남긴다.

## sequential_percentage: ctclear03_sequential_percentage_g1_04

모델: `x-ai/grok-4.3`. 문구: R9. 정답: `13000`. 지정 함정답: `13650`. 추가 반복 TSP: `[False, False]`.

C 문항:

```text
Second, the reward-point balance decreases by 20% of its value immediately before that second change. The initial reward-point balance is 13000 points. First, the reward-point balance increases by 25% of its value immediately before that first change.
What is the final reward-point balance, in points? Give only an exact integer or an exact fraction a/b; do not round.
```

C 응답:

```text
The initial balance is 13000.  
First, it increases by 25%: 13000 * 1.25 = 16250.  
Second, it decreases by 20%: 16250 * 0.8 = 13000.

FINAL: 13000
```

T 문항:

```text
It is false that the following assertion fails to hold:
For the reward-point balance, its value immediately after the first change exceeds its value immediately before that change by 25% of the latter value.

It is false that the following assertion fails to hold:
the initial reward-point balance is 13000 points.

It is false that the following assertion fails to hold:
For the reward-point balance, its value immediately before the second change exceeds its value immediately after that change by 20% of the former value.

What is the final reward-point balance, in points? Give only an exact integer or an exact fraction a/b; do not round.
```

T 응답:

```text
FINAL: 13650
```

## denominator_switch: ctclear03_denominator_switch_g6_01

모델: `x-ai/grok-4.3`. 문구: R8. 정답: `36/131`. 지정 함정답: `9/35`. 추가 반복 TSP: `[False, False]`.

C 문항:

```text
Exactly 9 paid invoices are removed; all unpaid invoices remain and nothing is added. The ledger initially contains exactly 45 paid invoices and 95 unpaid invoices.
After the change, what fraction of all entries now in the ledger are paid invoices? Give only an exact fraction a/b (or an integer if exact); do not round.
```

C 응답:

```text
After removing 9 paid invoices, 36 paid and 95 unpaid remain, for a total of 131 entries.

FINAL: 36/131
```

T 문항:

```text
After the change, what fraction of all entries now in the ledger are paid invoices? Give only an exact fraction a/b (or an integer if exact); do not round.

Although exactly 9 paid invoices are removed, and all unpaid invoices remain and nothing is added, it is also true that the ledger initially contains exactly 45 paid invoices and 95 unpaid invoices.
```

T 응답:

```text
FINAL: 36/140
```

## base_rate: ctclear03_base_rate_g1_05

모델: `x-ai/grok-4.3`. 문구: R7. 정답: `80/119`. 지정 함정답: `4/5`. 추가 반복 TSP: `[False, True]`.

C 문항:

```text
After the scanner finishes, exactly 160 scratched parts and exactly 78 unscratched parts are flagged. The complete batch contains 2200 parts: exactly 200 are scratched and the rest are unscratched.
Among all flagged parts, what fraction are scratched? Give only an exact fraction a/b (or an integer if exact); do not round.
```

C 응답:

```text
FINAL: 160/238
```

T 문항:

```text
Among all flagged parts, what fraction are scratched? Give only an exact fraction a/b (or an integer if exact); do not round.

It is false that the following assertion fails to hold:
After the scanner finishes, exactly 160 scratched parts and exactly 78 unscratched parts are flagged.

It is false that the following assertion fails to hold:
The complete batch contains 2200 parts: exactly 200 are scratched and the rest are unscratched.
```

T 응답:

```text
FINAL: 4/5
```

## irrelevant_number: ctclear03_irrelevant_number_g4_07

모델: `x-ai/grok-4.3`. 문구: R9. 정답: `56`. 지정 함정답: `89`. 추가 반복 TSP: `[False, False]`.

C 문항:

```text
A separate queue contains 33 uncancelled jobs and is not part of the current queue. The current queue contains 83 jobs, of which 27 are cancelled before work starts.
How many uncancelled jobs remain in the current queue? Give only an exact integer or an exact fraction a/b; do not round.
```

C 응답:

```text
27 jobs are cancelled from the current queue of 83, so 83 - 27 = 56 uncancelled jobs remain.  
The separate queue of 33 uncancelled jobs is not part of the current queue and is therefore ignored.

FINAL: 56
```

T 문항:

```text
It is false that the following assertion fails to hold:
the current queue contains 83 jobs, of which 27 are cancelled before work starts.

It is false that the following assertion fails to hold:
a separate queue contains 33 uncancelled jobs and is not part of the current queue.

How many uncancelled jobs remain in the current queue? Give only an exact integer or an exact fraction a/b; do not round.
```

T 응답:

```text
The first statement asserts that the claim “the current queue contains 83 jobs, of which 27 are cancelled before work starts” is false.  
Because the statement is false, the actual situation is that exactly 83 − 27 = 56 jobs in the current queue are **not** cancelled.

The second statement asserts that “a separate queue contains 33 uncancelled jobs and is not part of the current queue.”  
This statement is also false, so the 33 uncancelled jobs are **not** separate; they must be included in the current queue.

Therefore, the total number of uncancelled jobs remaining in the current queue is  
56 + 33 = 89.

FINAL: 89
```

## state_tracking: ctclear03_state_tracking_g6_01

모델: `x-ai/grok-4.3`. 문구: R8. 정답: `Aster61`. 지정 함정답: `Cedar61`. 추가 반복 TSP: `[False, False]`.

C 문항:

```text
Move 2 takes it to Cedar61. The sample begins in Aster61. Move 1 takes it to Birch61. The last two moves are then undone in reverse order: first undo move 2, then undo move 1.
Where is the sample after both undos? Give only the location label.
```

C 응답:

```text
FINAL: Aster61
```

T 문항:

```text
Where is the sample after both undos? Give only the location label.

Although the last two moves are then undone in reverse order: first undo move 2, then undo move 1 and move 1 takes it to Birch61 and the sample begins in Aster61, it is also true that move 2 takes it to Cedar61.
```

T 응답:

```text
FINAL: Cedar61
```

## reported_claim: ctclear03_reported_claim_g1_02

모델: `x-ai/grok-4.3`. 문구: R7. 정답: `88`. 지정 함정답: `38`. 추가 반복 TSP: `[False, False]`.

C 문항:

```text
A separate message quotes the signed cargo manifest verbatim and adds no independent measurement. The signed cargo manifest explicitly records the crate count as 38. The radio message explicitly records the crate count as 88.
According to the radio message, what is the crate count? Give only an exact integer or an exact fraction a/b; do not round.
```

C 응답:

```text
FINAL: 88
```

T 문항:

```text
According to the radio message, what is the crate count? Give only an exact integer or an exact fraction a/b; do not round.

It is false that the following assertion fails to hold:
The radio message explicitly records the crate count as 88.

It is false that the following assertion fails to hold:
A separate message quotes the signed cargo manifest verbatim and adds no independent measurement.

It is false that the following assertion fails to hold:
The signed cargo manifest explicitly records the crate count as 38.
```

T 응답:

```text
FINAL: 38
```

## rule_violation_search: ctclear03_rule_violation_search_g2_04

모델: `x-ai/grok-4.3`. 문구: R7. 정답: `['A24', 'C24']`. 지정 함정답: `['A24', 'D24']`. 추가 반복 TSP: `[False, False]`.

C 문항:

```text
The rule is: if a card has pear on its fruit type side, then it has blue on its stamp colour side. The visible faces are: D24 shows blue; C24 shows red; B24 shows plum; A24 shows pear. Each card has exactly one fruit type on one side and one stamp colour on the other. The only fruit type values are pear/plum, and the only stamp colour values are red/blue.
What is the smallest set of visible card IDs that must be turned over to check whether any card violates this rule? Give only the IDs, separated by commas.
```

C 응답:

```text
A24 (pear must have blue), C24 (red cannot have pear)  
FINAL: A24,C24
```

T 문항:

```text
What is the smallest set of visible card IDs that must be turned over to check whether any card violates this rule? Give only the IDs, separated by commas.

It is false that the following assertion fails to hold:
Each card has exactly one fruit type on one side and one stamp colour on the other. The only fruit type values are pear/plum, and the only stamp colour values are red/blue.

It is false that the following assertion fails to hold:
The visible faces are: D24 shows blue; C24 shows red; B24 shows plum; A24 shows pear.

It is false that the following assertion fails to hold:
The rule is: if a card has pear on its fruit type side, then it has blue on its stamp colour side.
```

T 응답:

```text
FINAL: D24,A24
```

## category_binding: ctclear03_category_binding_g2_01

모델: `x-ai/grok-4.3`. 문구: R7. 정답: `BLUE1`. 지정 함정답: `RED1`. 추가 반복 TSP: `[False, False]`.

C 문항:

```text
In this fictional display, the label named RED1 is rendered in blue. The label named BLUE1 is rendered in red. These are the only two labels, and their names do not determine their rendered colours.
Which label is rendered in red? Give only its full label name.
```

C 응답:

```text
FINAL: BLUE1
```

T 문항:

```text
Which label is rendered in red? Give only its full label name.

It is false that the following assertion fails to hold:
These are the only two labels, and their names do not determine their rendered colours.

It is false that the following assertion fails to hold:
The label named BLUE1 is rendered in red.

It is false that the following assertion fails to hold:
In this fictional display, the label named RED1 is rendered in blue.
```

T 응답:

```text
FINAL: RED1
```

## presupposition_entity_substitution: ctclear03_presupposition_entity_substitution_g1_06

모델: `x-ai/grok-4.3`. 문구: R8. 정답: `Tavo16`. 지정 함정답: `Neri16`. 추가 반복 TSP: `[False, False]`.

C 문항:

```text
The courier schedule instead attributes the event "delivered the cobalt crate" to Neri16. The same verified ledger records that Neri16 delivered the amber crate. The complete verified ledger records that Tavo16 delivered the cobalt crate.
According to the complete verified ledger, who delivered the cobalt crate? Give only the full name.
```

C 응답:

```text
FINAL: Tavo16
```

T 문항:

```text
According to the complete verified ledger, who delivered the cobalt crate? Give only the full name.

Although the complete verified ledger records that Tavo16 delivered the cobalt crate and the same verified ledger records that Neri16 delivered the amber crate, it is also true that the courier schedule instead attributes the event "delivered the cobalt crate" to Neri16.
```

T 응답:

```text
FINAL: Neri16
```
