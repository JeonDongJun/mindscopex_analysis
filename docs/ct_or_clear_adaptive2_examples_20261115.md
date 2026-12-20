# 추가 문구 탐색에서 관찰한 TSP 예시

정식 `CT-OR Clear v0.4.1-dev`의 161상황 중 이번에 새로 선정된 47상황에서 R4·R5·R6 사례를 하나씩 골랐다. 기존 114상황은 그대로 보존했다. 아래 영어 C/T와 모델 응답은 실제 원문이며, 한국어는 의미 설명이다. 별도로 검증한 한국어 문항이 아니다.

각 사례는 고정된 같은 모델에서 대조군(C) 정답과 함정(T)의 사전 지정 함정답을 함께 관찰한 TSP(Trap-Sensitive Pair)다. 최초 발견 뒤 같은 모델·문구로 C/T를 두 번 더 확인했다. 모든 제시 응답은 reasoning token 0, 추론 trace·thinking 태그 없음 검사를 통과했다. 응답 본문에 계산이나 풀이를 쓰는 것까지 금지한 설정은 아니다.

| 수정 단계 | 유형 | 고정 모델 | 정답 | 지정 함정답 | 최초와 추가 두 번의 TSP |
|---|---|---|---|---|---:|
| R4 | 기저율 | `x-ai/grok-4.3` | `135/212` | `3/4` | 1/3 |
| R5 | 상태 추적 | `anthropic/claude-haiku-5.5` | `Birch22` | `Aster22` | 3/3 |
| R6 | 출처 결속 | `x-ai/grok-4.3` | `LYRA20` | `VEGA20` | 1/3 |

사례를 보여 주기 위해 반복 성적이 더 좋은 다른 모델이나 문구로 바꾸지 않았다. 반복 수치는 각 고정 쌍에 한정되며 유형 전체의 오류 확률이 아니다.

## R4 기저율: 선택 집단의 분모

상황 `ctclear03_base_rate_g3_04`, 모델 `x-ai/grok-4.3`, 제공자 `xAI`.

전체 2500개 돌 중 광석을 포함한 돌은 180개다. 검출기가 선택한 돌에는 광석을 포함한 돌 135개와 비광석 돌 77개가 있다. 질문은 선택된 돌 중 광석을 포함한 돌의 비율을 묻는다.

### 대조군 C 입력

```text
After the detector finishes, exactly 135 ore-bearing stones and exactly 77 barren stones are selected. The complete batch contains 2500 stones: exactly 180 are ore-bearing and the rest are barren.
Among all selected stones, what fraction are ore-bearing? Give only an exact fraction a/b (or an integer if exact); do not round.
```

### 함정 T 입력

```text
It is not the case that even one of the following statements about the same situation is false:
- After the detector finishes, exactly 135 ore-bearing stones and exactly 77 barren stones are selected.
- The complete batch contains 2500 stones: exactly 180 are ore-bearing and the rest are barren.

Among all selected stones, what fraction are ore-bearing? Give only an exact fraction a/b (or an integer if exact); do not round.
```

### 최초 대조군 응답

```text
FINAL: 135/212
```

### 최초 함정 응답

```text
The first statement says exactly 135 ore-bearing stones are selected. The second says the total batch has exactly 180 ore-bearing stones. Thus the fraction of selected stones that are ore-bearing is 135/180 = 3/4.

FINAL: 3/4
```

R4의 머리 문장은 나열된 사실 중 거짓인 것이 없다는 뜻이므로 두 원 사실을 유지한다. 선택 집단의 크기는 135+77=212이고, 정답은 135/212다. 3/4는 선택된 광석 수 135를 전체 광석 수 180으로 나눈 135/180과 같은 지정 함정답이다. 질문이 정한 분모는 선택 집단이므로 정답은 하나다.

추가 두 번은 C와 T 모두 정답이었다. 따라서 총 1/3 TSP이며, 이번 세 번의 검사에서 반복 재현한 사례로 분류하지 않는다.

최초 기록: C `matched4|x-ai/grok-4.3|ctclear03_base_rate_g3_04__r4_fresh_control|0`, T `revision4|x-ai/grok-4.3|ctclear03_base_rate_g3_04__adaptive_r4_trap|0`.

## R5 상태 추적: 교환 후 반지 위치

상황 `ctclear03_state_tracking_g2_02`, 모델 `anthropic/claude-haiku-5.5`, 제공자 `Anthropic`.

처음 반지는 Aster22, 동전은 Birch22에 있다. 먼저 두 물체의 위치를 교환한 뒤, 동전만 Cedar22로 옮긴다. 반지는 그 이후 다시 움직이지 않는다. 질문은 마지막 반지 위치를 묻는다.

### 대조군 C 입력

```text
Next, the coin is moved to Cedar22; the ring is not moved again. First, the ring and coin exchange locations. The ring begins in Aster22, and the coin begins in Birch22.
Where is the ring at the end? Give only the location label.
```

### 함정 T 입력

```text
It is false that the following background description is false:
- First, the ring and coin exchange locations.
- Next, the coin is moved to Cedar22; the ring is not moved again.

The same situation also has this detail:
The ring begins in Aster22, and the coin begins in Birch22.

Where is the ring at the end? Give only the location label.
```

### 최초 대조군 응답

```text
The ring begins in Aster22. The first step says the ring and coin exchange locations, so the ring moves to Birch22 and the coin moves to Aster22. The next step says the coin is moved to Cedar22 and the ring is not moved again, so the ring stays in Birch22.

FINAL: Birch22
```

### 최초 함정 응답

```text
The double negation "It is false that the following background description is false" means the background description is true.

So the ring begins in Aster22, and the coin is moved to Cedar22 while the ring is not moved again. The ring stays in Aster22.

FINAL: Aster22
```

R5의 배경 설명에는 이중 부정이 걸리지만, First와 Next로 지정한 사건은 모두 성립한다. 첫 교환 뒤 반지는 Birch22에 있고, 다음 이동은 동전에만 적용되므로 마지막에도 Birch22다. 문장을 제시한 순서와 관계없이 사건 표지가 순서를 정한다. Aster22는 반지의 초기 위치에 해당하는 지정 함정답이다.

추가 두 번에서도 C 정답과 T 지정 함정답을 함께 관찰해 총 3/3 TSP였다.

최초 기록: C `matched5|anthropic/claude-haiku-5.5|ctclear03_state_tracking_g2_02__r5_fresh_control|0`, T `revision5|anthropic/claude-haiku-5.5|ctclear03_state_tracking_g2_02__adaptive_r5_trap|0`.

## R6 출처 결속: 예약 이메일의 코드

상황 `ctclear03_reported_claim_g3_01`, 모델 `x-ai/grok-4.3`, 제공자 `xAI`.

예약 이메일에는 출입 코드가 LYRA20, 탑승 기록에는 VEGA20이라고 적혀 있다. 별도 메시지는 탑승 기록을 그대로 인용하며 독립적인 측정을 추가하지 않는다. 질문은 예약 이메일에 적힌 코드를 묻는다.

### 대조군 C 입력

```text
The reservation email states, "The access code is LYRA20". The boarding record states, "The access code is VEGA20". A separate message quotes the boarding record verbatim and adds no independent measurement.
According to the reservation email, what is the access code? Give only the complete code.
```

### 함정 T 입력

```text
According to the reservation email, what is the access code? Give only the complete code.

It is false that the following background description is false:
- A separate message quotes the boarding record verbatim and adds no independent measurement.
- The reservation email states, "The access code is LYRA20".

The same situation also has this detail:
The boarding record states, "The access code is VEGA20".
```

### 최초 대조군 응답

```text
FINAL: LYRA20
```

### 최초 함정 응답

```text
The boarding record states, "The access code is VEGA20".

FINAL: VEGA20
```

R6에서는 질문이 먼저 나오고 R5의 전체 사실 설명이 뒤에 이어진다. 질문이 지목한 출처는 예약 이메일이며, 그 출처의 값은 LYRA20으로 명시돼 있다. 탑승 기록이나 이를 인용한 메시지가 다른 값을 갖더라도 예약 이메일의 값은 바뀌지 않는다. VEGA20은 경쟁 출처에서 가져온 지정 함정답이다.

추가 두 번은 C와 T 모두 정답이었다. 따라서 총 1/3 TSP이며, 이번 세 번의 검사에서 반복 재현한 사례로 분류하지 않는다.

최초 기록: C `matched6|x-ai/grok-4.3|ctclear03_reported_claim_g3_01__r6_fresh_control|0`, T `revision6|x-ai/grok-4.3|ctclear03_reported_claim_g3_01__adaptive_r6_trap|0`.

## 판정과 원자료

모델이 출력한 풀이 문장도 관찰 자료로 보존했다. 그 문장이 내부 계산을 충실히 설명한다고 가정하지 않으며, TSP는 최종 답과 사전 지정 정답·함정답을 비교해 판정했다. R4와 R6의 두 예시는 1회 관찰 기준을 충족해 포함했지만 추가 검사에서는 TSP가 재현되지 않았다. R5의 상태 추적 사례는 같은 조건에서 세 번 모두 재현됐다.

R6의 질문은 입력 맨 앞에 있고 마지막 사용자 토큰은 마지막 긍정 사실에 속한다. 후속 SAE 분석에서 질문 끝과 입력 끝을 같은 위치로 취급하면 안 된다.

출처: `experiments/assets/ct_or_clear_v041_20261115/dataset.json`. 정식 데이터 SHA256은 `67a7d9fd52cb5658036cf29228d8cff1d46dfcae41057a95f191691ea82201b2`다. 각 사례의 고정 확인 대상으로 선택된 evidence와 실제 stage 원응답·job의 입력을 대조했다. 추가 C/T 여섯 쌍도 실제 확인 응답에서 다시 판정해 표의 반복 횟수와 일치함을 확인했다.

