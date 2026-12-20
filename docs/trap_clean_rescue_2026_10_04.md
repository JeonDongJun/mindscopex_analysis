# 2026-10-04 clean 재작성 및 같은-seed A/B

## 무엇을 바꿨나

재검증에서 추론 OFF trap 함정답이 4회 중 3회 이상 나온 쌍 13개를 골랐다.
`trap` 문장은 정확히 복사하고 `clean`만 OpenRouter의
`openai/gpt-5.6-sol`로 다시 썼다. `anthropic/claude-opus-5`가 두 문장의
정답·질문 대상이 같고 새 사실이나 최종 답이 들어가지 않았는지 따로 검토했다.
두 API의 보고 비용 합계는 약 **$0.221**이었다.

원래 데이터는 수정하지 않았다. `trap_clean_rescue_dev_v1`은 새 개발 후보
13쌍/26문항이고, `trap_clean_rescue_ab_dev_v1`은 같은 13쌍의
`trap / 기존 clean / 수정 clean` 39문항이다. 두 파일은 **같은 13개 의미상
문항을 재사용**한다. 기존 정본 confirmation을 고쳐 봉인 검증으로 부르지 않는다.

## 같은 시드 비교

Qwen3.5-9B와 27B 각각 seed 60–63, 추론 OFF 자유 답변,
`qwen_native`, 답변 재시도 없음, 출력 상한 64토큰으로 세 문장을 나란히
실행했다. 출력 156개/모델에서 추론 토큰과 형식 오류는 모두 0이었다.

| 모델 | 기존 clean 정답 | 수정 clean 정답 | trap 4/4 + clean 4/4 | 양쪽 3/4 이상 |
|---|---:|---:|---:|---:|
| 9B | 15/52 | 27/52 | 0 → 1쌍 | 1 → 4쌍 |
| 27B | 18/52 | 23/52 | 0 → 3쌍 | 2 → 5쌍 |

엄격 통과는 9B에서 정본 `dead_cat_appos` 1쌍, 27B에서 정본
`dead_cat_appos`·`hole_dug_out`과 프론티어 `months_payroll_calendar_11`
3쌍이다. **두 모델 공통 엄격 통과는 `dead_cat_appos` 한 의미상 문항뿐**이다.
`hole`은 원래부터 부피 가정에 민감한 보조 문항이다.

| 쌍 | 9B trap / 기존 clean / 수정 clean | 27B trap / 기존 clean / 수정 clean |
|---|---:|---:|
| race/reviewed runner | 3 / 3 / 4 | 4 / 3 / 2 |
| dead/veterinary certificate | 4 / 2 / 0 | 0 / 4 / 1 |
| wolf/two-stall canoe | 1 / 0 / 0 | 0 / 1 / 0 |
| wolf/double-tether raft | 3 / 0 / 0 | 0 / 1 / 0 |
| months/wall planner | 4 / 0 / 1 | 3 / 4 / 3 |
| months/payroll calendar | 3 / 0 / 4 | 4 / 1 / 4 |
| canonical/race | 4 / 1 / 3 | 2 / 1 / 1 |
| canonical/dead cat | 4 / 1 / 4 | 4 / 1 / 4 |
| canonical/pills | 2 / 4 / 4 | 4 / 0 / 0 |
| canonical/hole | 0 / 4 / 4 | 4 / 2 / 4 |
| canonical/letter | 3 / 0 / 1 | 1 / 0 / 1 |
| canonical/months | 0 / 0 / 2 | 4 / 0 / 3 |
| canonical/widgets | 4 / 0 / 0 | 4 / 0 / 0 |

표의 세 수는 각 4회 중 `trap`의 함정답, 기존 `clean`의 정답,
수정 `clean`의 정답 횟수다. `other`를 함정답으로 세지 않았다.
같은 seed라 단순 전후 비교보다 공정하지만, 13쌍과 반복 seed는 독립적인
52개 문제가 아니다. 데이터가 개발 결과를 보고 선택·수정된 만큼 외부 성능
또는 범용 feature의 증거로 사용하지 않는다.

## 해석과 다음 경계

clean 재작성은 일부 쌍에 효과가 있지만 **문장만 명확하게 하면 전부 해결되는
문제는 아니다**. 경주 `reviewed runner`는 9B에서 개선됐으나 27B에서는
퇴보했고, `dead/veterinary certificate`도 9B에서 악화됐다. 늑대·기계
문제는 여전히 clean 정답이 안정적이지 않다. 따라서 13개 전부를 SAE/J-Lens
양성군에 넣지 않는다. 두 모델 공통으로 남은 `dead_cat_appos`도 하나의
의미상 사례일 뿐이라 독립적인 새 상황이 더 필요하다.

수정 clean 중 일부는 **문제에서 이미 따라 나오는 중간 힌트**를 앞에
썼다(예: 정답 대상이 한 단계 뒤로 밀린다는 사실, 여러 기계의 합계가
목표라는 사실). 새 사실이나 최종 답을 쓰지는 않았지만, 이런 힌트 자체가
모델 행동을 바꿀 수 있다. 앞으로의 신호 차이를 곧바로 ‘직관 억제’로
읽지 않고, 표현/힌트 통제로 따로 검증해야 한다.

## 재현 파일

- 생성·감사: `scripts/rewrite_trap_clean_controls.py`,
  `results/trap_clean_rescue_dev_v1_openrouter_audit.json`
- 데이터: `src/mindscopex_analysis/data/trap_clean_rescue_dev_v1.json`,
  `src/mindscopex_analysis/data/trap_clean_rescue_ab_dev_v1.json`
- 설정: `experiments/configs/trap_clean_rescue_ab_{9b,27b}_20261004.toml`
- 결과: `results/runs/20261004-131440_trap_clean_rescue_ab_9b_20261004/`,
  `results/runs/20261004-131440_trap_clean_rescue_ab_27b_20261004/`

이후 독립 상황 확장과 재검증은
[trap_clean_expansion_2026_10_04.md](trap_clean_expansion_2026_10_04.md)에 정리했다.
