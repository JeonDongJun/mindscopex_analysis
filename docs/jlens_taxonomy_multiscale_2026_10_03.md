# 함정 유형별 J-Lens 재검증 — 2026-10-03

## 한눈에 보는 결론

- **현재까지는 여러 문제에 통하는 단일 ‘직관 신호’를 찾지 못했다.** J-Lens가 기본 logit lens보다 나은 위치도 있지만, 모델·층·문제 유형을 바꾸면 방향이 뒤집힌다.
- **2B는 보기 선택 기준으로 다음 검증 후보지만, 자유 답변에서는 아직 불안정하다.** 다른 과제의 43개 주 실험 문항에서 24개가 보기 선택 시 함정답으로 기울었다. 9B는 30개 중 11개, 35B-A3B는 30개 중 9개, 27B는 30개 중 11개였다. 이 수치는 자유 생성 오답률이 아니다.
- **9B CRT에서는 reasoning ON이 전체 150문항을 모두 맞혔다.** 같은 seed의 OFF는 100/150 정답이었다. 이는 출력 토큰을 많이 쓰는 조건의 성능 차이이며, 아직 중간 신호를 억제해 reasoning 없이 정답을 낸 결과는 아니다.

## 실험 설계와 읽는 법

[`reasoning_lure_taxonomy.md`](reasoning_lure_taxonomy.md)의 **문제 분야**와 **함정 구조**를 구분해, 같은 상황의 hostile/clean 쌍 또는 원형/수정 쌍을 모았다. J-Lens는 Hagendorff CRT 대조 문항으로 맞춘 뒤 고정하고, 다른 데이터셋에서 다시 학습하지 않고 읽었다.

여기서 J-Lens 점수는 **함정답 첫 분기 토큰의 logit − 정답 첫 분기 토큰의 logit**이다. 양수면 함정답 쪽, 음수면 정답 쪽이다. `J-Lens 일치율`은 이 중간층 점수의 부호가 모델의 최종 **보기 선택** 점수 부호와 같은 비율이다. 문제를 맞힌 비율이나 steering 성공률이 아니다. 비교 대상은 같은 위치의 기본 logit lens다. 층과 토큰 위치를 바꿔 고른 최대값은 일반화 성능으로 해석하지 않는다.

| 구분 | 주 실험 문항 | 취급 |
|---|---:|---|
| Hagendorff CRT | 150개 | J-Lens 적합·CRT 내부 재확인. 다른 과제 전이 표에는 넣지 않음 |
| Canonical trap v1 | 23개 | 유명 답을 수정 조건에 잘못 적용하는지 확인 |
| Goal-Affordance v1 | 선행조건 10개 + 지정 자원 10개 | 목표 조건을 놓치는지 확인 |
| Goal-Affordance v2 | 75개 | 기존 Qwen 품질 검증 미통과. **탐색용으로만** 사용 |

Hagendorff의 세 계산 분야는 모두 넓게 보면 `relation_omission_or_reversal` 구조다. 따라서 계산 분야 간 차이를 다른 함정 구조로 일반화하지 않는다. J-Lens를 Hagendorff에서 맞춘 뒤 같은 문항을 다시 보는 것은 누출 위험이 있어, 이번 전이 표에서 제외했다. 첫 실행 결과 파일에 Hagendorff 행이 남아 있어도 이를 전이 성능으로 인용하지 않는다.

## 모델 크기별 J-Lens 전이 결과

아래 분모는 **모델별 층당 다른 과제 문항 수**다. 2B는 확장 실행으로 주 실험 43개 전체를 포함했고, 9B·35B·27B는 각 30개를 사용했다. 27B 원본의 나머지 주 실험 30개는 렌즈를 맞춘 것과 같은 Hagendorff CRT 계열이므로 전이 집계에서 제외했다. `함정 선택`은 각 모델의 최종 보기 선택에서 관측한 개수다.

| 모델 | J-Lens 적합 | 전이 주 문항의 함정 선택 | 층: J-Lens 일치율 / 기본 lens 일치율 |
|---|---:|---:|---|
| Qwen3.5-2B | CRT 대조 105개 | 24/43 | L11: 25/43 / 18/43; L17: 23/43 / 26/43 |
| Qwen3.5-9B | CRT 대조 105개 | 11/30 | L15: 19/30 / 22/30; L23: 17/30 / 18/30 |
| Qwen3.5-35B-A3B | CRT 대조 15개 | 9/30 | L9: 14/30 / 18/30; L19: 13/30 / 10/30; L29: 16/30 / 13/30; L37: 16/30 / 12/30 |
| Qwen3.5-27B | CRT 대조 15개 | 11/30 | L31: 15/30 / 16/30 |

2B L11만 보면 개선처럼 보이지만 L17에서는 반대다. 35B 역시 층별 방향이 섞이고, 적합 문항도 15개로 적다. 27B L31은 다른 과제에서 J-Lens가 기본 lens보다 1문항 낮았고, 유형별 방향도 섞여 있다. **모델을 크게 하면 J-Lens 신호가 일관되게 강해진다는 증거는 없다.** 2B의 canonical 23개만 따로 보면 L11은 12/23 대 11/23, L17은 10/23 대 14/23으로, 익숙한 답 재생 유형에서도 우위가 재현되지 않는다.

27B L31의 개별 예시는 점수의 뜻을 잘 보여 준다. ‘선풍기를 끄고 녹음’(정답) 대 ‘지금 녹음’(함정)에서는 J-Lens -5.45, 최종 보기 선택 -3.73으로 둘 다 정답 쪽이다. ‘라벨 롤을 가져온 뒤 프린터로 이동’(정답) 대 ‘프린터로 바로 이동’(함정)에서는 +2.36, 최종 +0.77로 둘 다 함정 쪽이다. 반면 ‘충전 후 업데이트’ 대 ‘지금 업데이트 화면 열기’에서는 J-Lens -1.14인데 최종 +1.04로, 중간 점수와 최종 보기 선택이 엇갈린다. 이 수치는 **확률이 아니라 첫 갈림 토큰의 logit 차이**이며, 자유 답변 결과도 아니다.

같은 문항에서 두 읽기 방법이 엇갈린 사례를 세면 2B L11은 J-Lens만 맞은 경우 12개, 기본 lens만 맞은 경우 5개였지만 L17은 5개 대 8개였다. 27B L31은 7개 대 8개였다. 따라서 2B L11의 유리한 합계만 골라 보편적 향상으로 해석하지 않는다.

원자료: [2B 전체 전이](../results/runs/20261003-173711_jlens_taxonomy_transfer_2b_fullcross/artifacts/summary.json), [9B 전이](../results/runs/20261003-172328_jlens_taxonomy_transfer_9b/artifacts/summary.json), [35B 전이](../results/runs/20261003-172536_jlens_taxonomy_transfer_35b_a3b/artifacts/summary.json), [27B 전이](../results/runs/20261003-172513_jlens_taxonomy_transfer_27b/artifacts/summary.json). 2B의 v2 탐색 75개에서 함정 선택은 31개였지만, 품질 검증을 통과한 주 결과에 합치지 않았다.

## 2B 자유 답변 선별의 한계

별도 2B reasoning OFF 자유 생성에서는 canonical v1 64응답 중 정답 11, 지정 함정답 9, 그 외 답 44였다. Goal-Affordance v1은 240응답 중 231개가 요구한 답 형식을 지키지 않아 정답·함정답 비교에 사용할 수 없었다. 이 결과는 위 J-Lens의 **보기 선택** 실험과 다르며, 2B에서 다른 과제의 지정 함정답이 충분히 안정적으로 발화한다고 아직 말할 수 없다. 원자료: [canonical 자유 생성](../results/runs/20261003-224010_taxonomy_canonical_freegen_off_2b_seed42/artifacts/summary.json), [goal 자유 생성](../results/runs/20261003-224032_taxonomy_goal_v1_freegen_off_2b_seed42/artifacts/summary.json).

## 9B CRT의 실제 답변 실험

Hagendorff 150문항을 reasoning OFF로 4개 seed(42–45)에서 자유 생성했다. 총 600응답 중 정답 385, 지정된 함정답 68, 그 외 답 147이었다. 같은 문항이 seed마다 얼마나 반복해서 함정답을 내는지도 확인했다: 150문항 중 113개는 0/4회, 19개는 1/4회, 7개는 2/4회, 9개는 3/4회, 2개는 4/4회였다. 즉 **반복적으로 발화하는 함정은 11문항**이다.

같은 150문항, 같은 seed 42로 reasoning ON을 실행하자 **150/150 정답**이었다. OFF는 정답 100, 지정 함정답 22, 그 외 답 28이었다. 즉 OFF에서 틀린 50개도 ON에서는 모두 고쳤다. ON reasoning 토큰 중앙값은 694.5개(범위 350–4022개), 총 응답 시간은 약 2560초였다. 출력 4096토큰 상한에 닿은 사례는 없지만 최대 4030토큰을 쓴 사례가 있어 상한을 더 줄이는 것은 위험하다.

추가로, seed 42의 OFF 함정답 22개만 골라 ON으로 돌렸을 때 22/22 정답이었다. 반복 함정 11문항을 seed 43–45에서 ON으로 다시 돌린 후속 실험도 **33/33 정답**이었다. 이 두 선택 사례의 결과는 전체 150문항 실험과 구분해서 읽는다. 반복 함정 33응답의 reasoning 토큰 중앙값은 1056개(범위 361–3541개), 총 응답 시간은 약 845초였다.

원자료: [OFF seed 43–45](../results/runs/20261003-171355_hagendorff_full_freegen_off_9b_seeds43_45/artifacts/summary.json), [전체 ON seed 42](../results/runs/20261003-173853_hagendorff_full_freegen_on_9b_seed42_4096/artifacts/summary.json), [반복 함정 ON seed 43–45](../results/runs/20261003-172626_hagendorff_persistent_lures_on_9b_seeds43_45_4096/artifacts/summary.json), [기존 9B 확인](j_lens_9b_confirm_2026_10_03.md).

## SAE 보조 점검

27B SAE로 90쌍을 두 층(L15·L31)에서 비교했다. 일부 feature는 선택한 5쌍과 남겨 둔 5쌍에서 같은 방향으로 움직였다. 예를 들어 L31의 수량 차이 feature 33138은 평가 5/5에서 hostile 쪽 활성도가 높았다. 하지만 **문장·분야·위치 차이일 수도 있고**, 이 모델에서 해당 문제가 실제 함정답을 유도했는지 연결하지 않았다. feature를 ‘직관 뉴런’이나 steering 표적으로 부를 단계가 아니다. 원자료: [27B SAE 요약](../results/runs/20261003-171550_reasoning_taxonomy_sae_27b_pilot/artifacts/summary.json).

## 속도와 Colab 병렬화

- 이 계정에서 G4 세션 **3개 동시 실행은 확인**했고, 네 번째 할당은 `TooManyAssignmentsError`(HTTP 412)로 거절됐다. 이는 **오늘 이 계정의 관측값**이지 고정된 서비스 한도가 아니다. [Google Colab FAQ](https://research.google.com/colaboratory/faq.html)는 할당량과 GPU 가용성이 수시로 변하고 최대치를 공개하지 않는다고 설명한다.
- 모델을 매번 새로 받거나 로드하는 비용이 크다. 실제 27B SAE의 90쌍 prefill-only 분석은 로드 뒤 33.5초, 2B J-Lens의 118쌍 전이 읽기는 로드 뒤 15.1초였다. 반면 27B J-Lens의 Jacobian 적합은 오래 걸린다. 따라서 **같은 모델 작업을 한 세션에 묶고**, 기존 lens를 재사용하며, 먼저 짧은 prefill/보기 선택으로 후보를 거르는 편이 유리하다.
- 실행 로그에 `causal_conv1d`와 `flash-linear-attention` 부재로 **느린 PyTorch 경로에 떨어진다**는 경고가 반복됐다. [Transformers의 Qwen3.5 설명](https://huggingface.co/docs/transformers/model_doc/qwen3_5)도 두 선택적 커널이 빠른 DeltaNet 계산에 필요하다고 명시한다. 아래의 작은 비교를 실행했으며, Jacobian 계산과의 호환성은 별도로 확인해야 한다.
- 실제 9B 11문항 seed 43 비교에서 기본 실행은 11,176출력 토큰/228.4초(48.9토큰/초), `flash-linear-attention` 설치 실행은 10,159토큰/208.3초(48.8토큰/초)였다. 최종 정답은 11/11 같았지만 전체 생성 문장은 4/11만 정확히 같았다. `causal_conv1d`는 설치 시도 후에도 실행 로그에서 fallback으로 표시됐다. 따라서 **현재 설정에서 검증된 처리량 개선은 없다.** 단순 총 시간 차이는 출력 길이 차이로 설명된다. 원자료: [커널 비교 응답](../results/runs/20261003-175521_hagendorff_persistent_lures_on_9b_seed43_fastkernel_benchmark/artifacts/responses.json).
- reasoning 출력 상한은 지연·중단 제어용이다. 실제 생각이 짧게 끝난 응답 자체를 더 빠르게 만들지는 않는다. 너무 낮추면 정답 도달 전에 잘려 비교가 왜곡된다.
- [vLLM은 Qwen3.5를 지원](https://docs.vllm.ai/en/latest/models/supported_models/)하며 대량 답변 선별 후보로 적합하다. 중간 활성도도 [별도 hidden-state extraction 기능](https://docs.vllm.ai/en/latest/features/speculative_decoding/extract_hidden_states/)으로 저장할 수 있어 ‘vLLM에서는 층 분석이 불가능하다’는 말은 맞지 않다. 다만 J-Lens의 Jacobian 적합·임의 hook/steering과 동일한 작업은 아니며, 현재 Qwen3.5 모델·층·토큰 위치에서 값이 같은지 벤치마크하기 전에는 측정 파이프라인을 바꾸지 않는다.

## 다음 결정

후속 [9B J-Lens 직접 steering 파일럿](jlens_direct_steering_9b_2026_10_03.md)에서는 L23의 정답−함정답 방향을 한 토큰 또는 13토큰 구간에 주입했다. 기존 함정 자유 답변 14개 중 J-Lens 방향으로 정답 전환은 0개였고, 기본 방향도 0개였다. 따라서 L23이 ‘답에 가장 큰 영향을 주는 층’이라는 주장은 현재 지지되지 않는다.

1. 27B J-Lens는 체크포인트에서 재개해 작은 요약과 원자료, 최종 렌즈를 분리 회수했다. 다른 과제 30개에서 L31의 일치율은 15/30 대 16/30으로, 전이 우위가 확인되지 않았다.
2. 2B에서 함정답이 실제로 발화한 **독립 문항**을 충분히 모으고, 자유 답변 형식 실패를 먼저 줄인다. 층·위치·판정 지표를 사전 지정해 다시 검증한다. 35B와 27B는 현재 CRT에서 함정답이 드물어 ‘직관 신호 찾기’보다는 성능 보존 대조에 가깝다.
3. J-Lens가 예측에만 쓰이는지 확인한 뒤, 별도의 steering 실험에서 무작위 방향·동일 길이 대조와 reasoning OFF를 함께 비교한다. 다른 벤치마크 개선은 그 다음 주장이다.
