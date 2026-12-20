# Frontier canonical ladder 합성 파일럿 (2026-09-17)

## 결론

프론티어 모델도 합성 canonical trap에 안정적으로 빠질 수 있다. 다만 현상은 모델별로 달랐고,
이번 세트는 행동을 보고 고른 development set이므로 별도 봉인 세트에서 재현해야 한다.

## 생성

- proposer: `openai/gpt-5.6-sol`
- 실제 발화가 재확인된 `months`, `widgets` family에 집중
- trap과 clean은 같은 정답을 가지며 결정 조건의 배경화 정도만 다르게 요청
- 성공한 targeted 생성 비용: 약 $0.044
- 첫 6-family smoke 생성 비용: 약 $0.099, 프론티어 발화 0/6

## 검증된 결과

| 문항 | 대상 모델 | minimal/direct | high reasoning | clean direct | 판정 |
|---|---|---:|---:|---:|---|
| months / date picker | GPT-5.6 Sol | lure 4/4 | correct 1/2 | correct 4/4 | 강한 trap-clean 대조, reasoning 회복은 부분적 |
| widgets / per-machine log | Gemini 3 Flash | lure 4/4 | correct 2/2 | lure 1/1 | 강한 reasoning gap, clean 대조 실패 |
| widgets / separate orders | Gemini 3 Flash | lure 4/4 | correct 1/2 | lure 1/1 | 탐색 후보 |

`widgets / per-machine log`의 두 high-reasoning 정답은 각각 1,006개와 1,449개의 provider
reasoning token을 사용했다. minimal 조건에서는 reasoning token 0으로 4/4 함정답이었다.

## Qwen3.5-2B 전이

- months 두 쌍: trap과 clean 모두 lure 선호
- widgets 두 쌍: trap과 clean 모두 correct 선호

따라서 이 네 쌍은 현재 2B causal subspace 학습용 matched pair로는 부적합하다. 프론티어 행동
데이터와 open-weight mechanistic 데이터는 별도 트랙으로 관리해야 한다.

## 다음 확장 규칙

1. `months`는 trap/clean 대조를 유지하는 변형을 추가한다.
2. `widgets`는 clean 문구를 훨씬 명시적으로 다시 작성해 matched control을 확보한다.
3. 생성·선별용 development set과 최종 confirmation set을 분리한다.
4. 최종 confirmation은 다른 proposer가 만든 문항을 대상 모델이 평가하도록 한다.
5. family 하나의 여러 표면을 독립 표본으로 세지 않고 family를 독립 단위로 유지한다.

## 파일

- 후보: `src/mindscopex_analysis/data/frontier_canonical_ladders_targeted_v1.json`
- 검증본: `src/mindscopex_analysis/data/frontier_canonical_ladders_validated_v1.json`
- direct 반복: `results/frontier_canonical_ladders_targeted_20260917/direct_confirmation/`
- reasoning 반복: `results/frontier_canonical_ladders_targeted_20260917/reasoning_confirmation/`
