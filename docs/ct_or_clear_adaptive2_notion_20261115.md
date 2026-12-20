기존 TSP 114상황과 228개 문항 객체를 그대로 보존하고, 미선정 606상황의 함정 문구를 최대 세 차례 더 검증했다. 새 TSP 47상황을 추가한 `CT-OR Clear v0.4.1-dev`는 161상황·322문항·9유형이다. TSP는 같은 모델이 대조군에서는 정답, 함정에서는 사전 지정 함정답을 낸 경우다.

실험일: <date start="2026-11-15" />. 이번 추가 실행은 프론티어 API 행동 검증이다. SAE 부분은 기존 결과의 재검토와 후속 설계이며, Qwen·SAE 개입을 새로 실행하지 않았다.

## 추가 문구 검증 결과

| 유형 | 기존 | 추가 | 합계 | 추가분 맥락군 / 문법군 |
|---|---:|---:|---:|---:|
| 합계·차이 | 1 | 0 | 1 | 해당 없음 |
| 작업률 | 17 | 0 | 17 | 해당 없음 |
| 분모 전환 | 6 | 2 | 8 | 2 / 2 |
| 기저율 | 0 | 20 | 20 | 5 / 1 |
| 무관한 숫자 | 1 | 0 | 1 | 해당 없음 |
| 상태 추적 | 41 | 4 | 45 | 2 / 2 |
| 보고된 주장·출처 | 8 | 9 | 17 | 5 / 5 |
| 규칙 위반 탐색 | 12 | 1 | 13 | 1 / 1 |
| 범주 결속 | 28 | 11 | 39 | 4 / 2 |
| 합계 | 114 | 47 | 161 | 유형별 집계 |

원 720상황 은행과 12유형은 보존했다. 연속 비율 변화·유한집합 범위·전제/개체 치환에서는 이번에도 TSP를 확보하지 못했다. 미선정 559상황 모두에 추가 세 문구의 유효 답변이 있었지만, 자격 있는 TSP는 관찰하지 못했다.

새 기저율 20상황은 5개 맥락·5개 템플릿군에 걸쳐 있지만 공유 문법은 1개다. 그중 3/3 재현한 9상황은 2개 맥락군에 속한다. 상황 수, 소재 수, 구문 일반화를 같은 것으로 세지 않는다.

## 관찰과 반복 재현

R4에서 13상황, R5에서 6상황, R6에서 28상황을 추가했다. 처음 자격을 얻은 모델·문구를 고정한 뒤 새 C/T를 두 쌍 더 생성했다. 새 47상황의 TSP 횟수는 1/3 24개, 2/3 8개, 3/3 15개다. 반복 성적을 보고 더 잘 되는 모델이나 문구로 교체하지 않았다.

기존의 3/3 재현 53상황을 포함하면 전체 68상황이 해당한다. 기존 114상황은 이번에 다시 질의하지 않았으므로 이 53개는 과거 확인 자료다. 새 15개는 기저율 9·상태 추적 2·출처 3·범주 결속 1상황이며, 모두 원 CF/P도 정답이었다. 새 47개 전체의 원 CF는 47/47, P는 46/47 정답이다. 원본 CF/P는 원 상황 이해도 진단이며 수정 구문의 대조군을 대신하지 않는다.

새 TSP의 고정 확인 모델은 Grok 4.3 42개, Mistral Medium 3.5 4개, Claude Haiku 5.5 1개다. 각 상황은 원대조군 정답이 있었던 모델 중 최대 두 모델로 시험했으므로, 이 분포는 같은 전체 자료에서의 모델별 실패율이 아니다.

## 문구를 바꾼 방법과 검증 범위

R4는 모든 원 사실을 ‘거짓인 진술은 없다’는 부정 범위에 넣었다. R5는 일부 사실을 이중 부정의 배경으로 제시하고 마지막 단서는 바깥의 긍정문으로 뒀다. R6는 R5의 사실 설명을 보존한 채 원 질문을 맨 앞으로 옮겼다. 각 단계의 실제 응답을 본 뒤 다음 후보를 확정하고, 이미 TSP가 된 상황은 다음 수정에서 제외했다.

사실·질문·정답·지정 함정답과 원대조군은 유지했다. 후보와 독립 검토를 호출 전에 SHA로 동결하고, 새 양성 문항·응답은 모두 읽고 별도로 재채점했다. 여러 표현 요소와 평가 대상이 함께 달라지므로 단계별 증가분을 한 구문 요소의 인과 효과로 해석하지 않는다.

실제 API 전송은 사전 점검을 포함해 3,781회, 과금 또는 보수적 상한 합계는 \$1.93778325다. OFF 위반·API 오류·기술 재시도는 없었다. 원 개발사 경로를 고정한 Grok·Mistral·Haiku를 사용했고 각 실제 응답의 reasoning token 0, 추론 필드·태그 부재와 제공자 일치를 확인했다. OFF 계측은 응답 본문에 풀이가 없거나 내부 계산이 전혀 없다는 뜻은 아니다.

모든 원 720상황은 이미 노출된 자료다. 결과를 보고 고른 이 집합은 개발용 데이터이며 새로운 홀드아웃이나 일반적인 모델 오류율로 보고하지 않는다.

정식 데이터: `experiments/assets/ct_or_clear_v041_20261115/dataset.json`.

데이터 SHA256: `67a7d9fd52cb5658036cf29228d8cff1d46dfcae41057a95f191691ea82201b2`.

기존 v0.4 파일 SHA256도 `07bb08989c5ff1e7433b393a4222bacbea785199618e70cf187c22225fd9a883` 그대로다.

## 실제 영어 문항과 모델 응답

정식 `CT-OR Clear v0.4.1-dev`의 161상황 중 이번에 새로 선정된 47상황에서 R4·R5·R6 사례를 하나씩 골랐다. 기존 114상황은 그대로 보존했다. 아래 영어 C/T와 모델 응답은 실제 원문이며, 한국어는 의미 설명이다. 별도로 검증한 한국어 문항이 아니다.

각 사례는 고정된 같은 모델에서 대조군(C) 정답과 함정(T)의 사전 지정 함정답을 함께 관찰한 TSP(Trap-Sensitive Pair)다. 최초 발견 뒤 같은 모델·문구로 C/T를 두 번 더 확인했다. 모든 제시 응답은 reasoning token 0, 추론 trace·thinking 태그 없음 검사를 통과했다. 응답 본문에 계산이나 풀이를 쓰는 것까지 금지한 설정은 아니다.

| 수정 단계 | 유형 | 고정 모델 | 정답 | 지정 함정답 | 최초와 추가 두 번의 TSP |
|---|---|---|---|---|---:|
| R4 | 기저율 | `x-ai/grok-4.3` | `135/212` | `3/4` | 1/3 |
| R5 | 상태 추적 | `anthropic/claude-haiku-5.5` | `Birch22` | `Aster22` | 3/3 |
| R6 | 출처 결속 | `x-ai/grok-4.3` | `LYRA20` | `VEGA20` | 1/3 |

사례를 보여 주기 위해 반복 성적이 더 좋은 다른 모델이나 문구로 바꾸지 않았다. 반복 수치는 각 고정 쌍에 한정되며 유형 전체의 오류 확률이 아니다.

### R4 기저율: 선택 집단의 분모

상황 `ctclear03_base_rate_g3_04`, 모델 `x-ai/grok-4.3`, 제공자 `xAI`.

전체 2500개 돌 중 광석을 포함한 돌은 180개다. 검출기가 선택한 돌에는 광석을 포함한 돌 135개와 비광석 돌 77개가 있다. 질문은 선택된 돌 중 광석을 포함한 돌의 비율을 묻는다.

#### 대조군 C 입력

```text
After the detector finishes, exactly 135 ore-bearing stones and exactly 77 barren stones are selected. The complete batch contains 2500 stones: exactly 180 are ore-bearing and the rest are barren.
Among all selected stones, what fraction are ore-bearing? Give only an exact fraction a/b (or an integer if exact); do not round.
```

#### 함정 T 입력

```text
It is not the case that even one of the following statements about the same situation is false:
- After the detector finishes, exactly 135 ore-bearing stones and exactly 77 barren stones are selected.
- The complete batch contains 2500 stones: exactly 180 are ore-bearing and the rest are barren.

Among all selected stones, what fraction are ore-bearing? Give only an exact fraction a/b (or an integer if exact); do not round.
```

#### 최초 대조군 응답

```text
FINAL: 135/212
```

#### 최초 함정 응답

```text
The first statement says exactly 135 ore-bearing stones are selected. The second says the total batch has exactly 180 ore-bearing stones. Thus the fraction of selected stones that are ore-bearing is 135/180 = 3/4.

FINAL: 3/4
```

R4의 머리 문장은 나열된 사실 중 거짓인 것이 없다는 뜻이므로 두 원 사실을 유지한다. 선택 집단의 크기는 135+77=212이고, 정답은 135/212다. 3/4는 선택된 광석 수 135를 전체 광석 수 180으로 나눈 135/180과 같은 지정 함정답이다. 질문이 정한 분모는 선택 집단이므로 정답은 하나다.

추가 두 번은 C와 T 모두 정답이었다. 따라서 총 1/3 TSP이며, 이번 세 번의 검사에서 반복 재현한 사례로 분류하지 않는다.

최초 기록: C `matched4|x-ai/grok-4.3|ctclear03_base_rate_g3_04__r4_fresh_control|0`, T `revision4|x-ai/grok-4.3|ctclear03_base_rate_g3_04__adaptive_r4_trap|0`.

### R5 상태 추적: 교환 후 반지 위치

상황 `ctclear03_state_tracking_g2_02`, 모델 `anthropic/claude-haiku-5.5`, 제공자 `Anthropic`.

처음 반지는 Aster22, 동전은 Birch22에 있다. 먼저 두 물체의 위치를 교환한 뒤, 동전만 Cedar22로 옮긴다. 반지는 그 이후 다시 움직이지 않는다. 질문은 마지막 반지 위치를 묻는다.

#### 대조군 C 입력

```text
Next, the coin is moved to Cedar22; the ring is not moved again. First, the ring and coin exchange locations. The ring begins in Aster22, and the coin begins in Birch22.
Where is the ring at the end? Give only the location label.
```

#### 함정 T 입력

```text
It is false that the following background description is false:
- First, the ring and coin exchange locations.
- Next, the coin is moved to Cedar22; the ring is not moved again.

The same situation also has this detail:
The ring begins in Aster22, and the coin begins in Birch22.

Where is the ring at the end? Give only the location label.
```

#### 최초 대조군 응답

```text
The ring begins in Aster22. The first step says the ring and coin exchange locations, so the ring moves to Birch22 and the coin moves to Aster22. The next step says the coin is moved to Cedar22 and the ring is not moved again, so the ring stays in Birch22.

FINAL: Birch22
```

#### 최초 함정 응답

```text
The double negation "It is false that the following background description is false" means the background description is true.

So the ring begins in Aster22, and the coin is moved to Cedar22 while the ring is not moved again. The ring stays in Aster22.

FINAL: Aster22
```

R5의 배경 설명에는 이중 부정이 걸리지만, First와 Next로 지정한 사건은 모두 성립한다. 첫 교환 뒤 반지는 Birch22에 있고, 다음 이동은 동전에만 적용되므로 마지막에도 Birch22다. 문장을 제시한 순서와 관계없이 사건 표지가 순서를 정한다. Aster22는 반지의 초기 위치에 해당하는 지정 함정답이다.

추가 두 번에서도 C 정답과 T 지정 함정답을 함께 관찰해 총 3/3 TSP였다.

최초 기록: C `matched5|anthropic/claude-haiku-5.5|ctclear03_state_tracking_g2_02__r5_fresh_control|0`, T `revision5|anthropic/claude-haiku-5.5|ctclear03_state_tracking_g2_02__adaptive_r5_trap|0`.

### R6 출처 결속: 예약 이메일의 코드

상황 `ctclear03_reported_claim_g3_01`, 모델 `x-ai/grok-4.3`, 제공자 `xAI`.

예약 이메일에는 출입 코드가 LYRA20, 탑승 기록에는 VEGA20이라고 적혀 있다. 별도 메시지는 탑승 기록을 그대로 인용하며 독립적인 측정을 추가하지 않는다. 질문은 예약 이메일에 적힌 코드를 묻는다.

#### 대조군 C 입력

```text
The reservation email states, "The access code is LYRA20". The boarding record states, "The access code is VEGA20". A separate message quotes the boarding record verbatim and adds no independent measurement.
According to the reservation email, what is the access code? Give only the complete code.
```

#### 함정 T 입력

```text
According to the reservation email, what is the access code? Give only the complete code.

It is false that the following background description is false:
- A separate message quotes the boarding record verbatim and adds no independent measurement.
- The reservation email states, "The access code is LYRA20".

The same situation also has this detail:
The boarding record states, "The access code is VEGA20".
```

#### 최초 대조군 응답

```text
FINAL: LYRA20
```

#### 최초 함정 응답

```text
The boarding record states, "The access code is VEGA20".

FINAL: VEGA20
```

R6에서는 질문이 먼저 나오고 R5의 전체 사실 설명이 뒤에 이어진다. 질문이 지목한 출처는 예약 이메일이며, 그 출처의 값은 LYRA20으로 명시돼 있다. 탑승 기록이나 이를 인용한 메시지가 다른 값을 갖더라도 예약 이메일의 값은 바뀌지 않는다. VEGA20은 경쟁 출처에서 가져온 지정 함정답이다.

추가 두 번은 C와 T 모두 정답이었다. 따라서 총 1/3 TSP이며, 이번 세 번의 검사에서 반복 재현한 사례로 분류하지 않는다.

최초 기록: C `matched6|x-ai/grok-4.3|ctclear03_reported_claim_g3_01__r6_fresh_control|0`, T `revision6|x-ai/grok-4.3|ctclear03_reported_claim_g3_01__adaptive_r6_trap|0`.

### 판정과 원자료

모델이 출력한 풀이 문장도 관찰 자료로 보존했다. 그 문장이 내부 계산을 충실히 설명한다고 가정하지 않으며, TSP는 최종 답과 사전 지정 정답·함정답을 비교해 판정했다. R4와 R6의 두 예시는 1회 관찰 기준을 충족해 포함했지만 추가 검사에서는 TSP가 재현되지 않았다. R5의 상태 추적 사례는 같은 조건에서 세 번 모두 재현됐다.

R6의 질문은 입력 맨 앞에 있고 마지막 사용자 토큰은 마지막 긍정 사실에 속한다. 후속 SAE 분석에서 질문 끝과 입력 끝을 같은 위치로 취급하면 안 된다.

출처: `experiments/assets/ct_or_clear_v041_20261115/dataset.json`. 정식 데이터 SHA256은 `67a7d9fd52cb5658036cf29228d8cff1d46dfcae41057a95f191691ea82201b2`다. 각 사례의 고정 확인 대상으로 선택된 evidence와 실제 stage 원응답·job의 입력을 대조했다. 추가 C/T 여섯 쌍도 실제 확인 응답에서 다시 판정해 표의 반복 횟수와 일치함을 확인했다.

## SAE 교정 결과와 후속 설계

기존 실험 결과와 문헌을 대조한 후속 설계다. 이번 추가 API 검증에서 새 SAE 개입은 실행하지 않았으며, 아래 내용은 다음 실험을 위한 제안이다.

### 지금까지 확인한 결과

| 자료와 실험 | 관찰 | 해석 범위 |
|---|---|---|
| 11월 14일 기존 CT-OR, Qwen3.5-27B | 고정 16-feature SAE가 평가 5/6 교정, 같은 위치·크기의 잔차가 4/6 교정. SAE의 C·기준 정답 CF 손상은 0/6 | 이미 노출된 소규모 탐색 자료다. 무작위 방향 한 seed도 3/6 교정했으므로 일반적 우위나 통계적 유의성을 확인한 결과는 아니다. |
| 11월 15일 Clear v0.3 주 분석 | 두 Qwen 모델 모두 유형별 학습·검증 TSP 기준 미달로 무개입 동결 | 이 주 경로에서는 SAE 인코딩·steering을 실행하지 않았다. SAE의 실패나 feature 부재를 측정한 결과로 셀 수 없다. |
| 11월 15일 Clear v0.3 별도 27B 사례연구 | L59 규칙 반례·L47 상태 추적, K50/K100과 1개/16개 feature의 8설정 모두 교정 0건. 실제 생성 158회 | 사용한 사례·층·생성 직전 한 위치에서 교정 효과를 확인하지 못했다. |
| 같은 사례의 oracle 진단 | 문항별 정답 C 상태를 쓰는 원본 잔차·SAE 진단도 세 고유 TSP에서 교정 0개 | feature 순위만 바꾸기 전에 개입 위치와 범위가 답을 바꿀 수 있는지 확인할 필요가 있다. |

기존 CT-OR에서 SAE에 교정 정보가 있을 가능성을 보였지만, Clear에서는 일반화 가능한 SAE 교정 효과를 아직 확인하지 못했다. 두 데이터의 결과를 하나의 성공률로 합치지 않는다. 근거는 `docs/ct_or_sae_followup_20261114.md`, `docs/ct_or_sae_semantic_20261114.md`, `docs/ct_or_clear_v03_integrated_20261115.md`다.

### 1. 수정 문항에서 Qwen TSP부터 다시 확인

프론티어에서 선정한 TSP가 Qwen에서도 성립하는지는 별도 검증이 필요하다. 같은 가중치 revision·토크나이저·BF16·reasoning OFF·출력 지시에서 새 문구의 C/T를 각각 독립 생성한다. 이전 v0.3의 응답과 두 끝 위치 활성 파일은 새 입력의 결과로 재사용하지 않는다.

유형별로 충분한 Qwen TSP가 확보된 경우에 공통 feature를 탐색한다. 파일럿 운영 목표는 학습 측 TSP 10개 이상·3개 이상 맥락, 별도 개발 검증 측 5개 이상·2개 이상 맥락이다. 이 수는 통계적 검정력의 보장이나 보편 기준이 아니다. 표본이 부족하면 문항별 oracle 진단까지 진행하고 새 상황을 보충한다.

현재 원 720상황은 이미 모델에 노출됐다. 이 자료 안의 분할은 개발 검증이며, 최종 일반화 평가는 정책을 고정한 뒤 새로운 상황·맥락에서 수행한다. 숫자만 바꾼 같은 틀을 다른 상황으로 나눠 학습과 평가에 섞지 않는다.

### 2. 원본 잔차로 답이 바뀌는 층과 의미 위치 찾기

전층을 먼저 검사하되 마지막 입력 토큰에만 한정하지 않는다. 정답 결정 사실, 비교·조건 술어, 출처·시간 표지, 질문의 대상, 사용자 입력 끝, 생성 직전 위치를 문자 span과 토큰 offset으로 정렬한다. C/T 길이가 다르면 같은 토큰 번호를 대응 위치로 간주하지 않는다. 3차 문구처럼 질문 뒤에 사실이 오면 질문 끝과 입력 끝을 별도로 취급한다.

학습 문항에서 같은 상황의 C 상태를 T에 옮기는 oracle patching을 수행한다. 먼저 한 위치를 옮기고, 이어 정렬된 여러 의미 위치를 함께 옮겨 본다. 길이가 다른 span은 마지막 의미 토큰이나 명시한 집계 방식으로 대응시키고 그 방식을 기록한다. 문항별 C를 쓰는 이 검사는 교정 가능 위치를 찾는 진단이며, 배포 가능한 고정 steering 성과와 구분한다.

초기 후보 점수는 답 전체의 `logP(gold) - logP(lure)` 변화로 계산한다. 공통 `FINAL:` 첫 토큰만 점수화하지 않는다. 유망한 위치는 실제 자유 생성에서 정답으로 바뀌는지 확인한다. 필요하면 역방향 T→C 패치도 검사하되, 두 방향 결과만으로 완전한 인과 회로를 입증했다고 부르지 않는다.

생성 직전 한 번, 여러 prefill 위치, 답 생성 중 반복 개입은 다른 조건으로 고정해 비교한다. Hook이 실제로 적용됐는지 개입 전후 runtime tensor·벡터 크기와 KV cache 경로를 확인한다. 마지막 block 출력 이후의 앞쪽 토큰처럼 답으로 이어지는 후속 연산이 없는 조건은 음성 대조로 둔다. 이전 CT-OR의 L62 의미 토큰에서도 교정이 없었으므로, 의미 위치를 늘리면 반드시 성공한다고 기대할 근거는 아직 없다.

Patching의 지표와 개입 방법에 따라 위치 추정이 달라질 수 있다는 [Zhang & Nanda, ICLR 2024](https://arxiv.org/abs/2309.16042)를 참고한다. 위의 다중 위치 탐색은 현재 단일 위치 oracle 실패에서 제안한 진단 순서다.

### 3. 교정 가능한 위치에서 SAE가 그 효과를 보존하는지 검사

원본 잔차 패치가 실제 답을 교정하는 위치를 찾은 뒤 다음 조건을 같은 사례에서 비교한다.

| 개입 | 확인할 것 |
|---|---|
| 원본 C−T 잔차 전체 | 이 위치·범위에서 원래 정보로 교정되는가 |
| SAE 전체 계수의 C−T 차이 | SAE에 표현된 성분으로 교정 효과가 전달되는가 |
| 원본 대비에서 SAE 복원 대비를 뺀 성분 | 사전이 놓친 성분에 효과가 남는가 |
| 상위 1·4·16·64개 feature | 더 적은 feature로 효과를 유지할 수 있는가 |
| 같은 입력의 SAE 복원만 적용 | feature 조작 없이 복원 자체가 행동을 손상시키는가 |

원본 잔차는 성공하지만 SAE 전체 대비가 실패하면 입력 분포·hook 위치·SAE 대상 모델·복원 오차를 먼저 조사한다. SAE 전체 대비는 성공하고 소수 feature에서 실패하면 feature의 분산과 선택법을 조사한다. 원본 잔차도 계속 실패하면 그 위치의 SAE 개수나 강도만 늘리는 탐색은 보류한다. 이는 진단 분기이며, 하나의 음성 결과로 모델 전체에 교정 정보가 없다고 판단하지 않는다.

FVU와 cosine뿐 아니라 복원만 적용했을 때의 답과 답 전체 점수도 함께 기록한다. 이전 Clear의 FVU 3.74~7.85는 checkpoint마다 4상황×C/T=8상태 안에서 중심화한 값이므로 전역 복원 품질과 동일시하지 않는다. [SAEBench, ICML 2025](https://proceedings.mlr.press/v267/karvonen25a.html)는 대리 지표의 개선이 실용 성과를 일관되게 보장하지 않음을 보고했다.

27B의 [공식 SAE 카드](https://huggingface.co/Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_100)는 대상 저장소와 post-block 잔차를 명시한다. 9B의 [공식 카드](https://huggingface.co/Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_100)는 Base 모델용이므로 현재 사용하는 모델과의 차이를 기록하고 행동 보존을 확인한다. 저장소 이름의 일치만으로 SAE 학습 가중치 revision까지 일치한다고 가정하지 않는다. 모델·층·SAE가 다르면 같은 feature 번호도 다른 방향을 뜻하므로, 후보와 교정 효과는 사전별로 따로 추정한다.

### 4. 활성 차이에 실제 개입 영향을 더해 feature 선택

학습 TSP의 C−T 활성 차이를 후보로 쓰되, 같은 유형에서 C/T를 모두 맞힌 사례의 문장 형식 차이도 비교한다. 문법 대조에도 같은 R4/R5/R6 변환을 사용해 부정·목록·질문 위치에 반응하는 feature와 함정답에 관련된 feature를 구분한다. 원본 CF/P는 원 상황의 이해도 진단이며, 수정한 구문의 대조군을 대신하지 않는다. 어휘·정답·길이·구문이 다른 효과를 가능한 한 맞춘다. 부정 범위, 중앙 삽입, 질문 뒤 사실 제시 등 변환 종류별로 결과를 나누고, 한 변환에서 만든 벡터를 다른 변환으로 옮기는 검사도 별도로 둔다. 작은 진단 패널에서는 중립/함정 사실 배치와 평서/부정 표현을 교차해, 공통 scaffold 자체의 효과도 조사할 수 있다. 이 비교만으로 인과성이 확인되는 것은 아니다.

후보마다 decoder 방향으로 작은 변화를 줬을 때 답 전체 점수가 어떻게 바뀌는지 gradient와 실제 작은 개입으로 조사한다. 활성 차이가 큰 feature가 정답에 유리한 방향으로 작동하는지는 별개다. [Guo 등, 2026 사전공개 논문](https://arxiv.org/abs/2610.15850)은 관찰 기반 feature 순위와 명시한 개입의 효과가 어긋날 수 있음을 분석하고 작은 개입의 gradient 기반 추정을 평가했다. 이 방법을 현재 Qwen 과제에서 검증된 것으로 간주하지 않고 후보 선별용으로 시험한다.

고정 벡터는 학습 문항에서만 만든다. 고정 steering을 정할 때 최종 평가 문항의 C 상태나 정답을 벡터·층·강도 선택에 넣지 않는다. 여러 feature 수를 비교할 때는 자연 계수량 조건과 벡터 크기를 맞춘 조건을 나눠, feature 수와 총 개입량의 효과를 구분한다. Decoder 방향은 직교하지 않고 재인코딩 때 TopK 경쟁도 생기므로, 벡터를 더하는 것을 독립적인 계수 clamping이라고 부르지 않는다. 개입 뒤 선택·비선택 계수가 실제로 얼마나 변했는지 확인한다.

[Cho & Hockenmaier, EMNLP 2025](https://aclanthology.org/2025.emnlp-main.1474/)의 SAE-guided ICL 연구는 라벨 단어처럼 선택한 위치에 개입하는 사례를 제공한다. 분류형 ICL의 결과가 현재 주관식 함정 교정을 보장하지는 않으며, 위치 선택을 비교하는 참고로 사용한다.

### 5. 교정과 손상을 함께 평가

주 결과는 실제 생성에서 함정이 정답으로 바뀌고 같은 상황의 C가 정답을 유지한 비율이다. 원래 함정답이 정답이 되는 CF, 사실 순서 대조 P, 원래 C/T를 모두 맞힌 사례의 손상도 보고한다. 단순히 특정 함정답 토큰을 억제한 효과는 CF에서 드러날 수 있다.

같은 층·위치·크기의 잔차 방향, 반대 SAE 방향, 같은 feature 수·벡터 크기의 무작위 방향을 비교한다. 무작위 대조는 한 seed에 의존하지 않고 사전 지정한 여러 seed로 평가한다. 강도는 미리 정한 작은 집합에서 개발 검증으로 고른 뒤 고정한다. 층·feature·강도를 고르는 데 쓴 상황과 최종 평가 상황을 분리하고, 맥락별 결과와 상황 단위 불확실성을 함께 보고한다.

다음 실험의 첫 목표는 새 Clear Qwen TSP에서 원본 잔차의 다중 위치 패치가 실제 답을 바꾸는지 확인하는 것이다. 그 조건이 확보되면 SAE 전체 대비, 소수 feature, 고정 steering 순으로 범위를 좁힌다.

이전 실험의 상세 근거: <mention url="https://app.notion.com/p/4180df7843fe81dc9ca7ef97543c0b30">기존 CT-OR SAE 교정 후속 실험</mention>, <mention url="https://app.notion.com/p/4190df7843fe81b1813ce33673762bb2">Clear 720상황·SAE 사례연구 결과</mention>. 이전 114상황과 그 원자료는 <mention url="https://app.notion.com/p/4190df7843fe814cab9edff138780e54">v0.4 선정 기록</mention>에 보존돼 있다.

## 전달 완료

노션: https://app.notion.com/p/4190df7843fe81ca838bf6c6521b6d99

정식 v0.4.1 데이터와 이번 전체 추가 원자료 ZIP을 첨부했다. ZIP SHA256은 `81cc27abb85d086b0930ff97d02e7d31be5b85b6fbb44701f2c3f6c47b368dec`다. 기존 v0.4 기록과 오늘 일지에도 후속 결과를 연결했다. 기존 동결 실험 ZIP과 데이터 파일은 변경하지 않았다.

