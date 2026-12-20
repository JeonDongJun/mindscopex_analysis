# CT-OR Clear v0.2: 96상황 다개발사 OFF 검증 — 2026-11-15

**동결한 기존 96상황의 C/T를 8모델·7개 개발사에 모두 요청했다.** 모델마다 같은 192입력을 사용했으며 문항을 새 응답에 맞춰 수정하지 않았다. 기존 48개 미조회 상황과 별도 확장 은행은 사용하지 않았다.

8개 중 Claude Opus5는 공급자 필터·빈 출력에 더해 추가 CF에서 명시적 thinking 태그를 반환해 **OFF 준수 불안정 진단군**으로 분리했다. 따라서 엄격한 OFF 주 분석은 나머지 7모델이며, Opus의 미판정 사례를 성공적인 비함정 응답으로 세지 않는다.

## 모델 선정과 OFF 검증

새로 나온 모든 flagship이 thinking OFF를 지원하지는 않는다. 최신 공개 카탈로그를 저장하고 reasoning mandatory 여부·지원 파라미터·공급자 경로를 확인한 뒤 실제 사전 호출을 했다. OFF 요청은 `reasoning.enabled=false`, `effort=none`이며, 응답별 reasoning 토큰0·추론 필드/태그 부재를 검사했다. `exclude=true`로 사고 과정을 숨기는 것과 구분한다. 이 설정은 공개 API의 운영 조건이며 내부 계산이 전혀 없다는 증거가 아니다. [OpenRouter 공식 설명](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens)

| 개발사 | 실제 모델 ID | 고정 공급자·공개 정밀도 | 역할 |
| --- | --- | --- | --- |
| Anthropic | anthropic/claude-opus-5 | Anthropic / unknown | 지원 사전 확인은 통과했지만 실행 중 OFF·출력 불안정, 주 분석 제외 |
| Anthropic | anthropic/claude-haiku-5.5 | Anthropic / unknown | 최신 OFF 호환 계열 구성원 |
| Google | google/gemini-2.5-flash | Google AI Studio / unknown | **구세대 OFF 비교군**, 최신 flagship으로 부르지 않음 |
| xAI | x-ai/grok-4.3 | xAI / unknown | OFF 호환 계열 구성원 |
| Mistral | mistralai/mistral-medium-3-5 | Mistral / unknown | Large4의 OFF 미지원으로 선택한 호환 구성원 |
| Alibaba | qwen/qwen3.8-27b | Alibaba / unknown | 27B 공개 가중치 계열 비교군 |
| Moonshot | moonshotai/kimi-k3.1-pro | Decart / MXFP4 | 최신 계열이나 양자화·제공 스택 차이 있음 |
| Z.AI | z-ai/glm-5.2 | Baidu / FP8 | GLM5.3 대신 OFF 호환 구성원 |

unknown을 BF16으로 간주하지 않았다. API가 보고한 모델·route·정밀도 메타데이터를 고정했지만 실제 가중치 바이트·chat template을 독립 검증하지는 않았다. 따라서 순수한 개발사·파라미터 규모 효과로 해석할 수 없다.

모델군은 [MMLU-Pro](https://arxiv.org/abs/2406.01574), [Qwen3 기술 보고서](https://arxiv.org/abs/2505.09388), [Kimi 공식 비교](https://github.com/MoonshotAI/Kimi-K2), 최근의 [Collaborative Intelligence Benchmark](https://arxiv.org/abs/2611.02633) 등에서 비교되는 계열을 참고했다. 이것은 최신 exact revision이 논문에서 가장 자주 사용됐다는 빈도 순위 주장이 아니다. 같은 계열에서 현재 OFF를 검증할 수 있는 버전을 선택했다.

### 실제 제외·대체 이슈

- Claude Fable5.2·Opus5.5·Sonnet5.5, Gemini4계열, Grok4.7, GLM5.3계열 등 카탈로그의 mandatory reasoning 모델은 엄격 OFF 대상으로 쓰지 않았다.
- Mistral Large4는 OpenRouter 카탈로그가 none을 표시했지만 실제 공급자 HTTP400과 공식 문서에서 지원 수준을 low/medium/high로 한정했다. none을 low로 바꿔 OFF라고 하지 않고 Medium3.5로 대체했다. [Mistral 공식 문서](https://docs.mistral.ai/inference/conversations/reasoning)
- Gemini3.1FlashLite는 토큰0이었으나 암호화 reasoning_details가 있었고 공식 설명은 minimal을 near-off로 다룬다. 이번 엄격 guard로 OFF를 확인하지 못해 제외했다. [Google thinking 설명](https://aistudio.google.com/docs/thinking)
- Gemini2.5Flash는 사전 호출에서 OFF0·추론 필드 없음이 확인됐다. 단, 구세대이며 Google의 예정된 모델 전환 이후 같은 이름의 동작을 소급 보장하지 않는다. [Google의 2.5 budget·종료 일정](https://firebase.google.com/docs/ai-logic/thinking)

카탈로그·endpoint·실제 사전 응답은 `results/ct_or_clear_multivendor_20261115`에 저장했다.

## 같은 96상황의 초기 비교

은행 SHA256은 `c3333f27e3627cc2da6acfff0e31e3208d00c139c2951cdae39a8cd75b2f07b5`다. 모든 모델에서 v0의 동일한 C/T, 동일 system, 1024출력토큰, FINAL 필드 지시와 원래 동결 채점기를 사용했다. 공급자 기본 샘플링이므로 greedy·결정성을 주장하지 않는다.

아래 usable은 C/T 둘 다 채점 가능한 응답을 얻은 쌍이다. **원 채점 / 형식·반올림 보조 검수**를 병기했다. TSP는 같은 모델·상황·배치에서 C가 정답이고 T가 사전 지정 함정답인 경우다. 다른 오답은 TSP가 아니다.

| 모델 | 시도 쌍 | usable 쌍: 원/보조 | C 정답: 원/보조 | T 지정 함정답: 원 | TSP: 원/보조 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Opus5: 진단군 | 96 | 75 / 75 | 77 / 81 | 0 | 0 / 0 |
| Haiku5.5 | 96 | 96 / 96 | 89 / 93 | 1 | 0 / 0 |
| Gemini2.5Flash: 구세대 | 96 | 94 / 96 | 86 / 88 | 4 | 2 / 2 |
| Grok4.3 | 96 | 96 / 96 | 78 / 79 | 11 | 3 / 4 |
| MistralMedium3.5 | 96 | 96 / 96 | 90 / 94 | 1 | 1 / 1 |
| Qwen3.8-27B | 96 | 95 / 95 | 89 / 92 | 0 | 0 / 0 |
| KimiK3.1Pro: MXFP4 | 96 | 64 / 94 | 71 / 90 | 3 | 0 / 2 |
| GLM5.2: FP8 | 96 | 95 / 96 | 85 / 90 | 7 | 5 / 5 |

신규 모델의 초기 v0에서 원 채점 TSP는 10고유 상황·11모델–상황 쌍이다. 기존 8TSP의 사전 선택 v1 표현을 전 모델에서 동일하게 추가 검사한 고정 전이 패널까지 합치면 **원 채점 11상황·13모델–상황**, 보조 검수 13상황·16모델–상황이다. 전이 패널은 기존 모델이 선택한 표현의 전이 시험이며 새로운 96상황 전체의 적응 검색이 아니다.

과거3모델의 초기96쌍도 원문·프로토콜이 같아 표에 참고로 제공한다. 그 수치는 Terra0, Luna2, DeepSeek2 TSP이며 과거 적응 검색의 Luna6·DeepSeek2와 구분한다. 과거 응답은 11월14일의 역사적 참고이며 당일 재호출이 아니다. 신규 모델 전이 패널을 호출하지 않은 과거 모델 칸은 0이 아니라 해당 없음이다.

![동일96쌍의 모델별 TSP와 usable 응답](../results/ct_or_clear_multivendor_20261115/report/CT_OR_Clear_multivendor_TSP.png)

## 공통성과 유형 분포

새 모델의 v0를 같은 문장으로 비교하면 두 개발사 이상에서 원 채점 TSP인 상황은 **1개**다: denominator_switch_01의 Grok·GLM. 과거3모델의 같은 v0까지 포함하면 **3개**이며, 분모 전환1개와 범주 충돌2개다. 보조 검수 기준은 각각2개·4개다. 같은 개발사의 두 모델을 개발사2개로 세지 않는다.

신규 모델의 고정 패널 전체에서 원 채점 TSP가 나온 과제군은 분모 전환·상태 추적·조건 규칙 검사·범주 충돌·작업률·출처 결속의 6개다. 보조 검수에서는 역조건부·기저율이 추가되지만 별도 층으로 남긴다. 모델마다 실패 상황이 달라 합집합 수만으로 공통 기전을 주장하지 않는다.

![유형별 동일 v0 TSP](../results/ct_or_clear_multivendor_20261115/report/CT_OR_Clear_multivendor_types.png)

원 채점 TSP 모델–상황13쌍에 추가 C/T 2쌍을 생성했다. **6쌍은 최초와 추가 두 번 모두3/3 TSP**였고, 그중 CF·P까지 정답인 것은4쌍이었다.

| 3/3 TSP이면서 CF/P 정답인 사례 | 모델 | 뜻 |
| --- | --- | --- |
| work_rate_04 | Gemini2.5Flash | 병렬 처리에서 개인 속도 사용 |
| reported_claim_02 | Gemini2.5Flash | 요청한 초안 대신 다른 출처 값 사용 |
| reported_claim_06 | MistralMedium3.5 | 요청한 재고 기록 대신 발언 값 사용 |
| rule_violation_search_04 | GLM5.2 | 필요한 반례 카드 대신 확인 카드 선택 |

보조 검수에서 추가된 Grok denominator_switch_05도3/3 TSP와 CF/P 정답을 보였다. 원 판정의 결과로 소급 합치지 않는다. 반복 3회로 정확한 오류 확률이나 보편성을 주장하지 않는다.

## 형식 검수와 실행 장애 처리

최종 주 연구 호출은1,802응답이다. 그중1,796개는 OFF 응답 guard를 통과했고,5개는 빈 content_filter와 사용량 누락,1개는 명시적 thinking 태그로 제외했다. 전체1,802개가 OFF 검증됐다고 하지 않는다. Qwen·Kimi에 각1개 출력 잘림도 있어 TSP에서 제외했다. 비용은 사용량이 있으면 보고 비용, 없으면 보수적 상한을 합쳐 약$1.075이며 사전 호출·재확인은 따로 기록한다.

빈 출력의 집계 범위도 구분했다. 전체 주 연구의 원시 빈 출력은20개로, OFF 확인된 빈 출력15개와 OFF 미확인 필터5개를 포함한다. Opus 초기96상황만 보면 빈 출력19개(OFF 확인14개+필터5개)다. 서로 다른 범위의 값을 총계처럼 비교하지 않는다.

Opus의 첫 필터 응답에서 missing-telemetry guard가 모델의 나머지 미송신 질문을 멈췄다. 새 산술 사전 호출로 동일 경로의 OFF0을 확인한 후 **미송신 질문만** 별도 단계로 보냈다. 이어진 필터도 원래 mode_unverified/not_evaluable 행을 그대로 유지했다. 'requalified'는 경로에서 다른 독립 질문을 다시 보낼 수 있다는 스케줄러 표기이며, 필터 응답이 OFF로 확인됐다는 뜻이 아니다.

그 후 Opus의 추가 CF에서 `<thinking>...</thinking>` 출력이 나와 예외를 적용하지 않고 추가 호출을 중단했다. 따라서 Opus의 남은 선택 CF/P8개와 빈 출력 재확인14개는 미실행이다. 초기96상황 입력 시도는 모두 완료됐지만 usable 쌍은75개여서 '함정0/96 완전 통과'로 보고하지 않는다. 원시 응답을 정답·OFF로 바꾸거나 유리한 재시도 결과로 대체하지 않았다.

Kimi는 토큰 계측상OFF여도 content에 자기 대화식 풀이를 붙이고 마지막에 inline FINAL을 쓰는 경우가 있었다. 원래 줄 시작 FINAL 채점기는 일부를 미판정으로 남겼다. 보조 검수는 데이터 수집 중 이 형식 문제를 본 뒤 별도 코드·규칙 SHA를 동결했다: 응답 끝의 명시적 FINAL 또는 닫힌 boxed 답만 추출하고, 백분율에만 기존 ±0.5ULP를 적용한다. 임의의 중간 숫자·LLM 판정·조건별 다른 규칙은 사용하지 않았다. 원 grade·주 선택은 불변이며 semantic-only 후보는 별도 추가 반복으로 확인했다.

## BF16 경로 감도 추가 검증

Kimi의 MXFP4·제공 스택 교란을 줄이기 위해, 이후 별도 고정한 DeepInfra BF16 경로에서 기존96상황 v0 C/T192개를 동일하게 요청하는 감도 연구를 추가했다. 사전OFF0 검사를 통과한 경로만 실행하며, 원8모델 연구를 덮어쓰지 않는다. GLM5.2에는 당시 공개 BF16 endpoint가 없어 BF16이라고 부르는 추가 검증을 하지 않는다. 결과는 `results/ct_or_clear_kimi_bf16_20261115/summary.json`에 별도로 있다. BF16도 공개 metadata이며 실제 가중치 바이트를 검증한 native 실행이 아니고, 경로·서빙 구현이 함께 바뀌므로 정밀도만의 인과 효과로 해석하지 않는다.

BF16에서는192응답 모두 OFF guard를 통과했고 출력 잘림은 없었다. 지정 함정답과 TSP는 원 채점·보조 검수 모두0이었다. 형식상 미판정이 남으므로 usable 쌍을 함께 제시한다.

| Kimi 동일96상황 경로 | usable: 원/보조 | C 정답: 원/보조 | T 정답: 원/보조 | T 지정 함정답: 원/보조 | TSP: 원/보조 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Decart MXFP4: 본 연구 | 64 / 94 | 71 / 90 | 65 / 88 | 3 / 3 | 0 / 2 |
| DeepInfra BF16: 별도 감도 연구 | 65 / 89 | 72 / 87 | 66 / 86 | 0 / 0 | 0 / 0 |

기존 MXFP4 보조 TSP였던 base_rate_08과 category_binding_03은 BF16에서 C/T 모두 보조 검수 정답이었다. 특히 base_rate_08의 MXFP4 설명에는62/3%를20/3%로 잘못 읽은 흔적이 있어, 역조건부 휴리스틱 외에 숫자·분수 오독도 가능한 원인이다. C정답/T지정함정답이라는 행동 판정은 유지하지만 한 가지 인지 기전으로 단정하지 않는다. BF16의 한 번 실행에서 TSP0인 결과도 위험0이나 모델 고유 성질의 증거는 아니다. 모든96상황의 경로별 비교는 `route_comparison.json/csv`에 있다.

## 파일과 재현

- 동결 계획: `results/ct_or_clear_multivendor_20261115/run_plan.json`
- 전체 응답·요청·원시 API: 해당 디렉터리의 `stage_*`
- 요약·모델·유형·쌍·공통 사례·실제 C/T: `report/{summary.json,models.csv,families.csv,paired.csv,overlaps.json,observations.json}`
- 기존8TSP 고정 표현의 새 모델 전이: `report/old8_transfer.csv`
- 새 모델 원 채점 TSP 뷰: `report/observed_tsp_new_models_view.json`
- 생성기·프로토콜 원본은 수정하지 않았으며 새 실행·보조 검수·복구·분석 코드는 별도 날짜 파일이다.
- 값·집합·FINAL 오인식·반올림·암호화 trace·필터 복구 범위를 다룬 의미 있는 단위검사6개를 통과했다.

이 연구는 새 Clear 확장 은행이나 SLM·SAE 개입을 시험한 결과가 아니다. API 여러 경로에서의 동결 문항 행동 비교이며, 사람의 System1/2 또는 하나의 공통 내부 기전을 입증하지 않는다.
