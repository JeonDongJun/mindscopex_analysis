# 2026-10-04 trap/clean 데이터 확장 파일럿

## 핵심 결과

기존 clean 재작성에 이어 **새 pair 레코드 20쌍/40문항**을 만들었다.
이 중 11쌍은 기존 Hagendorff 문제에 **정답이 그대로인 clean**을 새로 붙인
것이고, 9쌍은 6개 유형에 걸쳐 만든 새 문제 상황이다. 따라서 ‘독립적인 새
상황 20개’가 아니라 **기존 11개에 새 대조를 붙임 + 신규 상황 9개**다.

| 출처 | 생성/검토 | 채택 | 9B 엄격 통과 | 27B 엄격 통과 |
|---|---:|---:|---:|---:|
| Hagendorff 원문 trap + 새 clean | 11 | 11 | 0/11 | 미실행 |
| 새 상황, 6개 유형 | 12 | 9 | 0/9 | 1/9 |

엄격 통과는 추론 OFF 자유 답변의 새 seed 4회에서 `trap 함정답 4/4`와
`clean 정답 4/4`를 동시에 만족한다는 뜻이다. 9B Hagendorff에서는
`growth_035`가 양쪽 3/4로 탐색 후보였다. **새 상황에서 두 모델이
공통으로 엄격 통과한 쌍은 없다.**

## 어떻게 만들었나

- 제안: OpenRouter `openai/gpt-5.6-sol`; 별도 논리·동일 정답·중복 검토:
  `anthropic/claude-opus-5`. Hagendorff 작업 약 $0.177, 새 상황 생성·검토
  약 $0.644, 합계 약 **$0.821**. 12개 새 상황 제안 중 3개는 기존 또는
  동시 제안 문항의 단순 재표현으로 판단해 제외했다.
- Hagendorff 원문 trap 문구는 그대로 보존했다. 원래 제공되는
  `control_question`은 **정답이 함정답 쪽으로 바뀌는 문제**여서, 이번 연구의
  ‘같은 정답의 clean 짝’으로 쓰지 않았다. 새 clean은 가격 차이·작업률·
  배가 관계를 앞에 드러내되 최종 답을 쓰지 않도록 했다.
- 새 상황은 `crt_difference`, `crt_growth`, `crt_rate`, `race`,
  `months`, `dead` 6유형에서 만들었다. 유명 문제의 사물과 숫자만 바꾼
  중복은 제외했다. 논리 검토는 **행동 검증의 대체가 아니다**.
- Qwen3.5-9B Hagendorff: seed 64–67. 새 상황의 9B/27B: seed 68–71.
  모두 `qwen_native`, 추론 OFF, 자유 생성, 재시도 없음, 최대 64토큰.
  같은 seed 4회는 독립적인 네 문제가 아니다.

## 행동 검증에서 확인한 것

### Hagendorff 11쌍 — 9B

| 유형 | 쌍 | trap 함정답 | clean 정답 | 판정 |
|---|---:|---:|---:|---|
| 가격 차이 | 9 | 문항별 1–3/4 | 문항별 0–2/4 | 엄격/탐색 통과 없음 |
| 배가 성장 | 1 | 3/4 | 3/4 | 탐색 후보 |
| 작업률 | 1 | 0/4 | 2/4 | 함정 미작동 |

이전 seed에서 반복 함정답이 나와 골랐던 가격 차이 문항도, 새 seed에서는
trap 자체가 흔들렸다. clean의 추가 관계 설명 역시 대부분을 구제하지 못했다.
출력 88개 중 형식 위반 17개가 있었으므로, 이 세트는 특히 답 표면/출력
프로토콜 검토가 필요하다.

### 새 상황 9쌍 — 9B/27B

| 유형·상황 | 9B trap/clean | 27B trap/clean |
|---|---:|---:|
| 차이: 두 허가증 가격 | 0/4 · 0/4 | 0/4 · 4/4 |
| 성장: 캐시가 찬 시각 | 0/4 · 0/4 | 0/4 · 4/4 |
| 작업률: 레이저 헤드 병렬 작업 | 2/4 · 1/4 | 0/4 · 4/4 |
| 작업률: 펌프 한 대의 연속 작업 | 1/4 · 4/4 | **4/4 · 4/4** |
| 경주: 추월한 사람의 순위 | 1/4 · 0/4 | 0/4 · 1/4 |
| 경주: 세 명 연속 추월 후 중간 주자 | 1/4 · 0/4 | 0/4 · 4/4 |
| 달력: 매월 28일의 존재 | 0/4 · 1/4 | 0/4 · 1/4 |
| 선행 불가능 상태: 무효 복권 | 0/4 · 4/4 | 0/4 · 4/4 |
| 선행 불가능 상태: 죽은 씨앗 | 0/4 · 4/4 | 0/4 · 4/4 |

각 칸의 앞 수는 trap의 함정답 횟수, 뒤 수는 clean의 정답 횟수다.
`other`/환각은 함정답으로 세지 않는다. 27B 펌프 문항은 정답 `5`,
함정답 `25`이며 새 seed 네 번 모두 trap `25`, clean `5`를 냈고
추론 토큰은 0이었다. 이는 **27B에서의 개발용 행동 후보 1쌍**이지
외부 봉인 검증이나 reasoning ON 구제의 증거는 아니다.

## 데이터 양에 대한 판단

원자료는 분명 늘었다. 하지만 SAE/J-Lens로 공통 함정 특징을 주장하는 데
필요한 **행동 검증 양성군**은 거의 늘지 않았다. 가격 차이 9개를 별개의
유형 9개처럼 세면 안 되고, 새 상황 9개도 대부분 trap에서 실제 함정답이
나오지 않았다. 새 clean을 더 노골적인 풀이로 만들면 정답률은 올릴 수
있겠지만, 그때는 ‘같은 문제에서 직관만 억제했다’는 해석이 어려워진다.

다음 확장은 무작위 대량 생성보다 **27B 펌프 문항의 구조를 보존한 독립 상황**과
9B `growth_035`의 근접 후보를 중심으로 진행한다. 생성과 논리 검토 뒤
추론 OFF 자유 답변의 양쪽 게이트를 먼저 통과시키고, 새 시드·다른 표현의
봉인 세트에서 다시 확인해야 한다. 추론 ON 정답 회복도 별도 게이트다.

## 재현 파일

- 생성·감사: `scripts/expand_hagendorff_clean_twins.py`,
  `scripts/generate_trap_clean_expansion.py`,
  `results/hagendorff_same_answer_clean_dev_v1_openrouter_audit.json`,
  `results/trap_clean_structural_expansion_dev_v1_openrouter_audit.json`
- 데이터: `src/mindscopex_analysis/data/hagendorff_same_answer_clean_dev_v1.json`,
  `src/mindscopex_analysis/data/trap_clean_structural_expansion_dev_v1.json`
- 설정: `experiments/configs/hagendorff_same_answer_clean_9b_20261004.toml`,
  `experiments/configs/trap_clean_structural_expansion_{9b,27b}_20261004.toml`
- 결과: `results/runs/20261004-132643_hagendorff_same_answer_clean_9b_20261004/`,
  `results/runs/20261004-133438_trap_clean_structural_expansion_9b_20261004/`,
  `results/runs/20261004-133438_trap_clean_structural_expansion_27b_20261004/`
