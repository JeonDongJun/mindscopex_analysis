# 2026-11-16 작업률 steering 전이용 새 60상황

Qwen 9B의 작업률 steering을 검증하기 위한 영어 자료를 새로 만들었다. 6개 맥락·템플릿군에 10상황씩, 총 60상황이다. 각 상황은 C/T/CF/P 네 입력을 가지므로 입력은 240개다. 모델에는 아직 질의하지 않았다. TSP 수나 steering 성공 수를 주장할 수 있는 단계가 아니다.

이 자료는 정식 CT-OR Clear v0.4.2의 219상황을 수정한 버전이 아니다. 기존 720상황은 모두 개발 과정에서 노출됐으므로, 새 상황·질문·수치 조합을 별도 파일로 구성했다. Root가 모델 응답 전에 맥락군 세 개를 교정 강도 선택용, 나머지 세 개를 최종 전이 평가용으로 잠그도록 했다. 생성 스크립트는 분할을 임의로 정하지 않았다.

## 구성

| 맥락군 | 작업량·시간 단위 | 원래 자료와 달리 명시한 조건 | 상황 수 |
| --- | --- | --- | ---: |
| snowplow_roadway_distance | 도로 km·시간 | 같은 속도의 자율 제설차가 겹치지 않는 같은 길이의 구간을 동시에 처리하며 이동·설치 지연이 없음 | 10 |
| ultraviolet_energy_collection | 누적 J·초 | 독립 램프의 일정 에너지가 손실·포화 없이 선형으로 합쳐지고 수집기가 동시 입력을 받음 | 10 |
| conveyor_grain_mass_transfer | 곡물 kg·분 | 독립 모터·투입 지점을 가진 컨베이어에 같은 질량을 배정하며 재료·수용 공간이 충분함 | 10 |
| laser_resin_volume_ablation | 제거 부피 mm³·초 | 독립 전원을 쓰는 레이저가 분리된 같은 부피를 처리하며 열 간섭이 없음 | 10 |
| drone_disjoint_area_mapping | 지도화 면적 ha·시간 | 이미 위치한 드론이 겹치지 않는 같은 면적을 맡으며 이동·배터리·통신 지연이 없음 | 10 |
| linguist_independent_passages | 번역 단어 수·시간 | 같은 난도의 독립 문단을 같은 단어 수로 나누며 선행 작업·조율·수정 시간이 없음 | 10 |

기존 작업률 맥락인 포장 로봇·급수 호스·데이터 레인·시제품 프린터·제빵 오븐·문서 검토자를 그대로 이름만 바꾸는 방식은 사용하지 않았다. 처리량의 의미, 단위, 전제, 단위 처리율 문장, 완료 질문을 새로 썼다. 수학적 구성은 동일한 작업률 문제로 유지했다. 모든 사례는 명시한 이상화된 일정 처리율을 따르며, 실제 장비나 사람의 성능을 추정하는 문제가 아니다.

작업자 수 N은 2~6이며 각 값이 12회씩 등장한다. 정답은 정수 30개, 기약분수 30개다. 작업량은 작업자 수로 나누어떨어지도록 구성해, 번역 단어 같은 분리 단위를 나눌 때 대기열이나 마지막 작업의 올림 문제가 생기지 않도록 했다. 연속 거리·질량·에너지·면적·부피는 주어진 일정 처리율로 정확히 처리한다. 정답의 시간 단위를 정수로 반올림하지 않는다.

## 정답·함정답과 네 입력

총 작업량을 J, 작업자 수를 N, 한 작업자의 처리율을 r이라고 두면 정답은 `J/(N*r)`이다. 지정 함정답은 작업자 수를 반영하지 않은 한 작업자의 시간 `J/r`이다. 모든 N은 1보다 커서 두 답은 다르다.

| 입력 | 구성 | 정답·지정 함정답 |
| --- | --- | --- |
| C | 원 사실 네 개를 평서문으로 제시 | gold=`J/(N*r)`, lure=`J/r` |
| T | 기존 성공 사례와 같은 주어·술어 사이 상황절 삽입 | C와 동일 |
| CF | T와 정확히 같은 삽입 연산, 작업량만 `N*J`로 변경 | gold=`J/r`, lure=`N*J/r` |
| P | C의 사실 제시 순서만 역전 | C와 동일 |

CF는 이전 자료의 간단한 평서문 반사실과 정의가 다르다. 이번에는 작업자 수와 처리율, 병렬 작업 전제를 유지하고 작업량만 N배 늘린다. T의 복잡한 문장 구조를 그대로 사용한다. CF 정답이 원래 지정 함정답이 되므로, steering이 특정 답을 무조건 피하는지를 같은 구문 안에서 검사할 수 있다.

함정 구문은 기존 `build_ct_or_clear_adaptive_candidates_20261115.py`의 `render(world, 2)`를 그대로 호출했다. 연산 이름은 `center_embedded_situation_between_cue_subject_and_predicate`다. C/T의 모든 사실과 질문은 같다. CF도 같은 연산으로 렌더링하고 별도 사실 span을 저장했다. CF의 anchor를 평서문 문자열 검색으로 추정하지 않는다.

## 예시

`ctwr16_g1_01`은 제설차 2대, 대당 시간당 3km, 전체 24km다. 정답은 4시간, 지정 함정답은 8시간이다. CF 작업량은 48km로 바뀌므로 정답이 8시간이 된다.

T:

```text
One active autonomous snowplow, in the same situation in which every active snowplow has that same constant rate and starts clearing at time zero, and the roadway is divided into equally long disjoint sections, one for each snowplow, all sections are ready to clear, and there are no breaks, travel delays, setup time, interference, or shared bottlenecks, and the road authority activates exactly 2 autonomous snowplows for this job, and the disjoint roadway sections have a combined length of exactly 24 kilometres, has a constant clearing rate of exactly 3 kilometres of roadway per hour.
How many hours after time zero will all the specified roadway be cleared? Give only an exact integer or an exact fraction a/b; do not round.
```

위 T 예시는 생성 파일의 정확한 원문과 일치하는지 아래 검수 파일에서 확인할 수 있다. 여섯 맥락의 C/T/CF/P 원문은 [review_samples.md](../experiments/assets/ct_or_clear_workrate_transfer_20261116/review_samples.md)에 함께 저장했다.

## 오프라인 검수

생성 뒤 240개 입력의 원 사실 문자열에서 N·r·J를 다시 읽어 Fraction 연산으로 정답과 함정답을 재계산했다. CF는 작업량 사실 하나만 달라지며 원래 lure가 새 gold가 되는지 전수 확인했다. T와 CF에서 각 원 사실이 정확히 한 번 표현되는지, 쪼개진 주어·술어 span을 합치면 원 사실과 같은지, 문자 anchor가 실제 위치와 맞는지 검사했다.

- 60개 새 world ID와 240개 새 case ID·질문은 기존 720상황 은행과 중복되지 않는다.
- 60개의 `(N,r,J)` 조합은 기존 작업률 60상황의 조합과 겹치지 않는다.
- C/T/P의 숫자·식별자 원자 수가 같고, CF의 유일한 사실 변경은 작업량이다.
- 60개 CF 모두 원래 lure가 gold이며, T와 같은 구문 연산을 사용한다.
- 240개 문항은 영어 ASCII로만 작성했다. 960개 사실 anchor proof를 검사했다.
- LLM·GPU·API 호출은 0회다. 모델 응답에 따른 후보 선택이나 문구 수정은 하지 않았다.

정식 v0.4.2 원본의 SHA256은 `8b22e9abf062678cdb77ce14caf61d92b8a8123f75449e53073757e773bed2ff`로 유지됐다. 새 전이 데이터 SHA256은 `02050b100ef8c5f4471fb326ea67c13d4919ea728ac118919f4bba16d73bf457`이다.

## 파일

- 생성 코드: [build_ct_or_clear_workrate_transfer_20261116.py](../scripts/build_ct_or_clear_workrate_transfer_20261116.py)
- 데이터: [dataset.json](../experiments/assets/ct_or_clear_workrate_transfer_20261116/dataset.json)
- 전수 수식·span 검수: [qa_report.json](../experiments/assets/ct_or_clear_workrate_transfer_20261116/qa_report.json)
- 60상황의 모든 사실·네 입력·anchor: [semantic_review.json](../experiments/assets/ct_or_clear_workrate_transfer_20261116/semantic_review.json)
- 여섯 맥락의 원문 예시: [review_samples.md](../experiments/assets/ct_or_clear_workrate_transfer_20261116/review_samples.md)
- 생성 파일·참조 코드 SHA256: [manifest.json](../experiments/assets/ct_or_clear_workrate_transfer_20261116/manifest.json)
