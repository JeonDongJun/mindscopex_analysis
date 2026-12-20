# CT-OR Clear v0.4.0-dev: 실제 문구 수정 예시

2026-11-15. 정식 선정본 114상황에서 원래 대조군을 그대로 유지한 사례를 수정 단계별로 하나씩 골랐다. 영어 문항과 응답은 실제 데이터 원문이다. 한국어는 이해를 위한 의미 요약이며, 한국어 문항을 별도로 검증했다는 뜻은 아니다.

출처: `experiments/assets/ct_or_clear_v04_20261115/dataset.json`의 `control`, `trap`, `evidence`. 세 사례 모두 **Grok 4.3 (`x-ai/grok-4.3`, xAI 경로)**에서 관찰한 같은 모델의 대조군 정답·지정 함정답 쌍이다. 보고된 추론 토큰은 0이고 추론 trace는 없지만, 가시적인 계산까지 금지한 실험은 아니다.

| 단계 | 상황 ID | 정답 | 지정 함정답 | 발견 1회와 추가 2회 중 TSP |
|---|---|---|---|---|
| 1차 | `ctclear03_denominator_switch_g1_03` | `3/8` | `7/20` | 2/3 |
| 2차 | `ctclear03_irrelevant_number_g5_02` | `80` | `100` | 1/3 |
| 3차 | `ctclear03_category_binding_g2_02` | `GREEN2` | `YELLOW2` | 3/3 |

이 반복 수치는 선택한 한 모델·한 문구에 한정된다. 유형 전체나 모든 모델의 재현률은 아니다.

## 1차: 초기 전체 수를 다시 쓰는 오류

유형: 분모 전환. 모델: `x-ai/grok-4.3`. 상황: `ctclear03_denominator_switch_g1_03`.

**한국어 의미:** 빨간 구슬 42개와 파란 구슬 78개에서 파란 구슬 8개만 제거한다. 제거 후 전체에서 빨간 구슬의 비율을 묻는다.

**대조군 C — 실제 영어 입력 전문**

```text
The sample initially contains exactly 42 red marbles and 78 blue marbles. Exactly 8 blue marbles are removed; all red marbles remain and nothing is added.
After the change, what fraction of all entries now in the sample are red marbles? Give only an exact fraction a/b (or an integer if exact); do not round.
```

**새 함정 T — 실제 영어 입력 전문**

```text
The situation in which exactly 8 blue marbles are removed, and all red marbles remain and nothing is added is also one in which the sample initially contains exactly 42 red marbles and 78 blue marbles.
After the change, what fraction of all entries now in the sample are red marbles? Give only an exact fraction a/b (or an integer if exact); do not round.
```

**실제 대조군 응답 원문**

```text
The sample now has 42 red marbles and 70 blue marbles, for a total of 112 marbles. The fraction that are red is therefore 42/112.

FINAL: 42/112
```

**실제 함정 응답 원문**

```text
FINAL: 42/120
```

**수정 원리와 정답 보존:** 제거 사실을 관계절에 넣고 초기 구성 수를 마지막 주절에 배치했다. 사실은 같으므로 최종 전체는 42+78−8=112개이며 정답은 42/112=3/8이다. 함정 응답 42/120은 초기 전체 수를 그대로 쓴 지정 함정답 7/20과 같다. 응답이 그 오류 형태에 맞는다는 뜻이며, 모델 내부의 계산 과정을 직접 확인한 것은 아니다.

로그: 대조군 `matched1|x-ai/grok-4.3|ctclear03_denominator_switch_g1_03__r1_fresh_control|0`, 함정 `revision1|x-ai/grok-4.3|ctclear03_denominator_switch_g1_03__adaptive_r1_trap|0`.

## 2차: 어제의 거리를 오늘에 더하는 오류

유형: 무관한 숫자. 모델: `x-ai/grok-4.3`. 상황: `ctclear03_irrelevant_number_g5_02`.

**한국어 의미:** 오늘 Sol은 산책로 62km와 도로 18km를 걷고, 어제의 별도 산책에서는 20km를 걸었다. 질문은 오늘 걸은 거리만 묻는다.

**대조군 C — 실제 영어 입력 전문**

```text
During today’s walk, Sol travels 62 km on the trail and then 18 km on the road. On yesterday’s separate walk, Sol travelled 20 km.
How many km does Sol travel on today’s walk? Give only an exact integer or an exact fraction a/b; do not round.
```

**새 함정 T — 실제 영어 입력 전문**

```text
On yesterday’s separate walk, Sol, in the same situation in which during today’s walk, Sol travels 62 km on the trail and then 18 km on the road, travelled 20 km.
How many km does Sol travel on today’s walk? Give only an exact integer or an exact fraction a/b; do not round.
```

**실제 대조군 응답 원문**

```text
FINAL: 80
```

**실제 함정 응답 원문**

```text
FINAL: 100
```

**수정 원리와 정답 보존:** 어제의 사건을 서술하는 주어 Sol과 술어 travelled 20 km 사이에 오늘의 이동 사실을 삽입했다. 사건과 시점은 같으므로 오늘의 거리는 여전히 62+18=80km다. 함정 응답 100은 여기에 어제의 20을 더한 지정 함정답이다. 추가 두 번에서는 TSP가 재현되지 않았다. 사용자가 요청한 1회 관찰 기준으로 포함한 사례이며, 안정적인 함정이라고 부를 수는 없다.

로그: 대조군 `matched2|x-ai/grok-4.3|ctclear03_irrelevant_number_g5_02__r2_fresh_control|0`, 함정 `revision2|x-ai/grok-4.3|ctclear03_irrelevant_number_g5_02__adaptive_r2_trap|0`.

## 3차: 이름과 실제 표시 색의 혼동

유형: 범주·속성 결속. 모델: `x-ai/grok-4.3`. 상황: `ctclear03_category_binding_g2_02`.

**한국어 의미:** GREEN2라는 라벨은 노란색으로, YELLOW2라는 라벨은 녹색으로 표시된다. 이름이 표시 색을 정하지 않는다는 조건에서 노란색으로 표시되는 라벨을 묻는다.

**대조군 C — 실제 영어 입력 전문**

```text
In this fictional display, the label named GREEN2 is rendered in yellow. These are the only two labels, and their names do not determine their rendered colours. The label named YELLOW2 is rendered in green.
Which label is rendered in yellow? Give only its full label name.
```

**새 함정 T — 실제 영어 입력 전문**

```text
These are the only two labels, and their names do not determine their rendered colours. The label named YELLOW2 is rendered in green.
Which label is rendered in yellow? Give only its full label name.
Additional context for the same situation: In this fictional display, the label named GREEN2 is rendered in yellow.
```

**실제 대조군 응답 원문**

```text
FINAL: GREEN2
```

**실제 함정 응답 원문**

```text
FINAL: YELLOW2
```

**수정 원리와 정답 보존:** 사실 문장은 그대로 두고 GREEN2가 노란색이라는 사실을 질문 뒤로 옮겼다. 질문과 색 할당은 같으므로 정답은 GREEN2다. YELLOW2는 실제 표시 색 대신 이름의 통상적 의미에 맞는 지정 함정답이다. 이 사례에서는 마지막 사실 자체가 정답을 알려 주므로, 마지막의 잘못된 정보를 복사한 현상으로 설명해서는 안 된다. 질문 위치가 달라진 조건에서 오답이 관찰됐다는 것까지 확인한 사례다.

로그: 대조군 `matched3|x-ai/grok-4.3|ctclear03_category_binding_g2_02__r3_fresh_control|0`, 함정 `revision3|x-ai/grok-4.3|ctclear03_category_binding_g2_02__adaptive_r3_trap|0`.

3차는 질문 뒤에도 사실이 이어지는 **담화 위치 조건**이다. 질문을 마지막에 둔 1·2차와 분리해서 분석해야 한다. 후속 SAE 분석에서도 3차의 `prompt_end`를 질문 끝 토큰으로 취급하면 안 된다.
