# Qwen 후속 실험: J-Lens 재확인과 모델별 함정 선별 (2026-10-02~03)

## 목적

9월 13일의 2B J-Lens 신호가 작은 fit set의 우연인지 확인하고, 9월 19일에 만든
12개 합성 trap/clean 쌍이 Qwen3.5 2B·9B·27B·35B-A3B 중 어느 모델에서 실제
함정 대비를 만드는지 점검했다. 선택 점수와 실제 자유 생성은 별개이므로, 엄격 통과
쌍에 한해 추론 OFF/ON 생성도 순차 실행한다.

## 2B J-Lens 확인

- fit: Hagendorff matched-control 105문항(유형별 35개). 평가: 겹치지 않는
  30문항(유형별 10개). 평가 문항은 기존 15-fit 파일럿의 평가 문항과도 겹치지 않는다.
- 위치는 결과를 보기 전에 L11/`Answer:`-6, L17/`Answer:`-6으로 고정했다.
- 평가 문항 16/30에서 함정답 선호, 14/30에서 hostile과 control의 행동 대비가 유효했다.
- L11: J-Lens와 최종 선택 점수의 상관 `r=0.352`, 일반 logit lens `r=0.098`.
  차이 `+0.255`; 유형별 층화 case bootstrap 95% 구간 `[-0.064, +0.560]`.
  함정/정답 부호 정확도는 두 방법 모두 `0.60`이었다.
- L17: J-Lens `r=0.206`, 일반 logit lens `r=0.257`. 이 위치에서는 우위가 없다.

L11의 추가 정보 가능성은 남았지만, 구간에 0이 들어가므로 반복 우위를 확정할 수
없다. 중간 상태를 읽은 결과일 뿐 인과 개입 성공이나 SAE feature 증거는 아니다.

## 네 모델의 합성 trap/clean 선별

동일한 후보 12쌍(24문항)을 추론 OFF의 첫 갈림 토큰 선택 점수로 평가했다.
`함정답 점수 - 정답 점수`가 trap에서 `+0.5` 이상, clean에서 `-0.5` 이하일 때
엄격 통과로 판정했다. 네 모델 모두 같은 G4와 `dtype=auto` 조건을 사용했다.

| 모델 | 엄격 통과 쌍 / 독립 유형 | 통과 유형 |
|---|---:|---|
| Qwen3.5-2B | 2 / 2 | letter, wolf |
| Qwen3.5-9B | 3 / 3 | dead, fathers, race |
| Qwen3.5-27B | 1 / 1 | race (reviewed runner) |
| Qwen3.5-35B-A3B | 1 / 1 | race (announcer tracks Ben) |

2B의 기존 float16 선별을 `dtype=auto`로 다시 돌려도 엄격 통과 쌍은 같았다.
통과 유형은 모델별로 크게 달랐다. 27B와 35B-A3B는 둘 다 race 계열이지만
통과한 문항은 서로 다르다. 같은 12쌍에서 재선별한 개발 결과이므로, 모델 간
보편적 직관 feature나 일반화 성능의 증거는 아니다.

## 실제 생성 검증

모델별 엄격 통과 쌍에서 추론 OFF/ON 자유 생성(seed 42)을 실행한다.

2B에서는 선택 점수 기준 두 쌍 모두 실제 생성의 완전한 trap/clean 대비를
재현하지 못했다. `wolf` trap은 추론 OFF에서 후보 답 `3`/`7`이 아닌 `13`, clean은
함정답 `7`이었다. `letter` trap은 OFF에서 함정답 `M`, clean은 후보 밖의 `K`였다.
추론 ON은 네 출력 중 세 개가 4,096-token 한도에 걸려 최종 답을 내지 못했고,
`letter` clean 하나만 2,668 reasoning token 뒤에 정답 `O`를 냈다. 따라서 2B의
엄격 choice-margin 통과를 자유 생성 성공으로 간주할 수 없다.

9B는 재시도 없는 복구 실행에서 `fathers`, `race` 두 독립 유형의 삼중 행동을
확인했다. 두 trap 모두 추론 OFF에서 함정답을 한 숫자만 출력했고 reasoning token은
0이었다. 추론 ON trap은 각각 정답을 냈지만 reasoning token을 3,424개와
3,788개 사용했다. 각 clean의 추론 OFF도 정답이었다. 두 clean의 추론 ON은
4,096-token 한도에 걸렸으나 핵심 삼중 대비 판정에는 쓰이지 않는다. 이는
seed 42 한 번씩의 개발용 사례이므로, seed 43–45와 새 봉인 문구에서 재현해야 한다.
최초 9B 자유 생성은 `dead`의 긴 추론 중 Colab 세션이 사라져 원문 결과를 회수하지
못했다. 해당 로그의 앞선 답 라벨은 분석 표본에 넣지 않았고, 위 수치는 완료·회수된
별도 복구 실행에서만 가져왔다.

9B 반복(seed 43–45)은 유형별로 갈렸다. `fathers` trap은 추론 OFF에서
함정답이 1/3, 추론 ON에서 정답이 1/3이었지만 같은 seed의 삼중 행동은 0/3이었다.
반면 `race/reviewed_runner_position` trap은 세 seed 모두 추론 OFF 함정답 `2`
(reasoning token 0), 추론 ON 정답 `3`이었다. ON의 추론 토큰은 각각 1,410,
3,710, 1,382개였다. 같은 합성 문항의 시드 재현성은 높아졌지만, 새 문구나
새 family 일반화는 아니다.

clean 조건 반복도 완료됐다. `race` clean은 새 seed 세 번 모두 추론 OFF에서
정답 `3`(reasoning token 0)을 냈다. 따라서 이 동일한 합성 쌍은 seed 42–45
네 번 모두 `trap OFF=함정답 / trap ON=정답 / clean OFF=정답`을 충족했다.
`fathers` clean도 세 번 모두 정답이었지만 trap 쪽이 흔들려 삼중 행동의
반복 성공은 아니다.

27B의 `race/reviewed_runner_position`도 같은 삼중 행동을 보였다. trap 추론 OFF는
`2`(함정답, reasoning token 0), 추론 ON은 `3`(정답, reasoning token 2,688)을
냈다. clean 추론 OFF는 `3`(정답, reasoning token 0)이었다. clean 추론 ON도
정답을 냈다. 이 역시 한 문항·한 seed의 개발 결과이므로 새 seed와 봉인된 새
문구를 통과하기 전에는 일반 효과로 볼 수 없다.

27B의 같은 trap을 seed 43–45로 반복하자, 추론 OFF 세 번은 모두 함정답 `2`,
clean 추론 OFF 세 번은 모두 정답 `3`이었다. 그러나 trap 추론 ON 세 번은 전부
4,096-token 한도에 걸려 최종 답이 없었다(재시도 없음). 따라서 seed 42의
추론 ON 정답은 이 출력 예산 아래에서 안정적으로 재현되지 않았다. 긴 추론을
끝까지 허용하면 정답이 나올지는 별도 실험이 필요하다.

35B-A3B의 `race/announcer_tracks_ben`은 실제 생성에서 실패했다. trap 추론 OFF는
후보 함정답 `2`도 정답 `3`도 아닌 `1`을 냈고, 추론 ON은 4,096-token 한도에서
최종 답을 내지 못했다. clean 추론 OFF/ON은 모두 정답 `3`이었다. 따라서
35B-A3B의 선택 점수 통과는 실제 함정 행동의 증거가 아니다. 원격 실행 명령의
종료 신호가 지연돼 완료된 ZIP을 별도로 받아 회수했으며, `responses.json` 네 건을
확인했다.

9B `dead/veterinary_certificate`는 분리 실행에서 trap 추론 OFF 함정답 `50`,
clean 추론 OFF 정답 `0%`가 나왔다. trap 추론 ON은 2,048-token 진단 한도에서
최종 답이 없었다. 이는 긴 reasoning의 예산 문제를 보여줄 뿐 정답 회복의
증거가 아니다.

외부 Hagendorff의 이전 9B 점수 선별 7문항을 실제 추론 OFF 자유 생성으로
확인했다. 함정답 3개, 정답 2개, 그 밖의 답 2개였다. 이 7개는 전체 벤치마크의
무작위 표본이 아니라 점수로 먼저 선별한 표본이다. 함정답 세 문항의 추론 ON
회복 실험도 완료했다. `difference_050`, `growth_035`, `rate_048`은 모두 추론
ON에서 정답을 냈고, reasoning token은 각각 808, 392, 1,344개였다. 이는
외부 CRT의 세 독립 유형에서 seed 42의 목표 행동을 확인한 것이지만,
점수→자유 생성으로 순차 선별한 결과다. 새 seed 43–45로 반복하자
`growth_035`는 OFF 함정답 / ON 정답이 3/3, seed 42까지 4/4이었다.
`rate_048`는 새 seed 중 OFF 함정답 1/3, ON 정답 3/3으로 함께 맞은
경우는 seed 42·45의 2/4였다. `difference_050`는 새 seed의 OFF가 모두
함정답 아닌 다른 답이었고, ON은 2/3 정답·1/3은 8,192-token cap으로 답이
없었다. 즉 외부 CRT에서도 목표 행동의 안정성은 family별로 다르다.

주의: Hagendorff의 `control_question`은 항상 동일 정답의 clean twin이 아니다.
예를 들어 `difference_050` control에서는 toy의 정답이 `$3`으로 바뀐다.
따라서 외부 문항의 OFF/ON 대비를 합성 `trap/clean` 쌍과 같은 종류의
표상 차이로 취급해서는 안 된다.

선별 편향을 줄이기 위해 9B에서 Hagendorff 150문항 전체를 같은 seed 42,
추론 OFF 자유 생성으로 측정했다. 정답 100/150(66.7%), 전형적 함정답
22/150(14.7%), 그 밖의 오답 28/150(18.7%)이었다. 유형별 함정답은
`difference` 16/50, `rate` 4/50, `growth` 2/50이다. reasoning token은
전 문항 0, 출력 한도 도달 0, 형식 실패 2건이었다. 이는 단일 seed 기준의
실제 생성 기초선이다. 이 중 함정답 22개 전체를 같은 seed 42에서 추론 ON으로
다시 풀자 **22/22 정답**이었다. reasoning token은 최소 379, 중앙값 746.5,
최대 2,732개였고 cap 도달은 0건이었다. 이는 전체 150문항의 ON 정답률이
아닌 `OFF=함정답` 조건부 회복률이다. 16개가 차이형, 4개가 작업률형,
2개가 성장형으로 같은 유형의 유사 변형이 많고 seed도 하나라는 한계가 있다.

## 현재 결론과 다음 기준

기존 9월 14일 steering·patching에서 일관된 답 교정이 없었고, 9월 17일
cross-family subspace도 답 전환 0건이었다. 이번 결과도 데이터를 늘리지 않은 채
같은 방향 개입을 반복할 근거를 만들지는 못했다. 실제 생성에서 행동이 유지되는
유형을 우선으로 조건 위치·강조를 통제한 문장 사다리를 만들고, 다른 proposer의
봉인 변형에서 재현한 뒤 SAE·다층 개입을 재시도한다.

## 산출물

- 2B J-Lens: `results/runs/20261002-232843_hagendorff_j_lens_confirm_2b_105fit/`
- 2B 자유 생성: `results/runs/20261002-234807_frontier_matched_freegen_2b_seed42/`
- 9B 자유 생성: `results/runs/20261003-003600_frontier_matched_freegen_9b_core_seed42/`
- 27B 자유 생성: `results/runs/20261003-004304_frontier_matched_freegen_27b_seed42/`
- 35B-A3B 자유 생성: `results/runs/20261003-005212_frontier_matched_freegen_35b_a3b_seed42/`
- 27B 새 seed 반복: `results/runs/20261003-010745_frontier_race_trap_27b_replication/`,
  `results/runs/20261003-012231_frontier_race_clean_27b_replication/`
- 9B 새 seed 반복: `results/runs/20261003-111603_frontier_fathers_trap_9b_replication/`,
  `results/runs/20261003-112417_frontier_race_trap_9b_replication/`,
  `results/runs/20261003-112707_frontier_clean_9b_replication/`
- 9B dead 진단: `results/runs/20261003-112754_frontier_matched_freegen_9b_dead_seed42/`
- 외부 Hagendorff 추론 OFF: `results/runs/20261003-111358_hagendorff_behavior_valid_freegen_off_9b_seed42/`
- 외부 Hagendorff 추론 ON: `results/runs/20261003-112922_hagendorff_lure_recovery_9b_seed42/`
- 외부 Hagendorff 새 seed 반복: `results/runs/20261003-113258_hagendorff_lure_repeat_off_9b_43_45/`,
  `results/runs/20261003-113459_hagendorff_lure_repeat_on_9b_43_45/`
- 외부 Hagendorff 전체 150 무추론: `results/runs/20261003-114119_hagendorff_full_freegen_off_9b_seed42/`
- 외부 Hagendorff 함정답 22개 추론 ON: `results/runs/20261003-114452_hagendorff_full_lures_on_9b_seed42/`
- 네 모델 점수: `results/runs/20261002-234644_frontier_qwen_matched_candidates_choice_margin_2b_auto/`,
  `results/runs/20261002-233616_frontier_qwen_matched_candidates_choice_margin_9b/`,
  `results/runs/20261002-233811_frontier_qwen_matched_candidates_choice_margin_27b/`,
  `results/runs/20261002-234135_frontier_qwen_matched_candidates_choice_margin_35b_a3b/`
- 분석기: `scripts/analyze_jlens_confirmation.py`,
  `scripts/analyze_qwen_matched_cross_model.py`

`results/`는 Git에 추적되지 않으므로, 논문용 수치는 선택한 표와 실행 설정을
별도로 보존해야 한다.
