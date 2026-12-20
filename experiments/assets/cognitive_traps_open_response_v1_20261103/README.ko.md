# CT-OR v1 — Cognitive Traps: Open Response

보기 없이 숫자·단어·짧은 문장으로 답하는 개발 데이터다. 본편은 영어 192문항,
한국어 대응본 192문항이며, 언어마다 12유형 × 4상황 × 4조건이다.
같은 48상황의 번역·조건 변형을 독립 상황으로 세지 않는다.

## 파일

- `en/core.json`, `ko/core.json`: 연구자용 문항·정답·오류 후보·oracle·원본 연결.
- `en/core_inputs.jsonl`, `ko/core_inputs.jsonl`: 문항당 system 1개와 user 1개만 있는 실제 입력.
- `*_responses.csv`: 정답·유형·조건을 숨긴 빈 응답 양식.
- `*_answer_key.csv`: 연구자용 정답표.
- `taxonomy.json`, `CATALOG.ko.md`: 12유형 및 유형별 영어 예시.
- `en/adaptive_development.*`: 기존 엄격 식별 후보 120행을 전환한 별도 개발 묶음.
- `en/iterative_development.*`: 이전 3회 반복의 126수정안 전체를 전환한 별도 개발 묶음.
- `source_exclusions.json`: 원문 가정이 조건부였던 작업률 개발 후보 10행의 제외 기록.

영어 전체 438행은 본편 192 + 추가 개발 246행이다. 추가 개발 문항은 같은 원본
상황에서 파생됐으며 기존 모델 응답으로 선택된 이력이 있다. 본편과 추가 개발
사이에는 같은 입력이 겹치므로 합계를 독립 함정 수로 사용하지 않는다.
보기 회전 복제본은 주관식에 의미가 없어 만들지 않았다.

## 조건

- `trap`: 예상 지름길 오답을 유도하도록 제시한 원문.
- `clean`: 같은 사실·질문을 목록으로 제시한 대조군. 실제로 쉽다는 보장은 없다.
- `counterfactual`: 결정적인 사실 또는 질문을 바꿔 원래 지름길 답이 정답이 되는 조건.
- `counterfactual_clean`: 반사실과 같은 내용을 목록으로 제시한 대조군.

추가 개발 묶음에는 대조군·범위 일치 대조군·질문 위치/문단/순서를 바꾼 후보가
있다. 조건 이름은 연구자 주석이며 모델에는 전달하지 않는다.

## 입력·채점

한 요청에는 `*_inputs.jsonl` 한 행의 `messages`만 보낸다. 이전 문항의 대화 기록,
정답, 지정 함정답, 유형, 조건, oracle은 보내지 않는다. 별도의 보기나 정답
범주 목록은 없으며 논리 문항도 자신의 말로 답할 수 있다.

숫자는 단위와 값으로 비교한다. `%` 문항의 단위 없는 숫자는 퍼센트 값이다.
예: `50`과 `50%`는 같은 값이고 `0.5`는 같은 값으로 간주하지 않는다.
분수·단위 변환·설명 속 복수 숫자를 임의로 추출하지 않는다.
논리 상태의 '결정 불가'와 '반드시 거짓', 존재하지 않은 사건과 정보 부족을
구분한다. 자동 채점 별칭에 없는 자유서술은 수동 검토 대상으로 보존한다.
모든 다른 답을 지정 함정답으로 묶지 않는다.

## 원문 변경 및 실험 상태

객관식 원본과 기존 관측 결과는 보존했다. 본편 작업률 16행/언어에는
전원 연속가동이라는 새 원자사실을 추가했다. 이는 정답 식별을 명확히 하는
새 의미 개정이며, 각 행의 `semantic_edits`에 정확한 문장을 기록했다.
나머지 본문은 원문과 동일하다. 보기·답 문자·정답 범주는 모델 입력에서 제거했다.

모든 주관식 행은 `not_run_open_response`다. 기존 객관식 성공률·4개 안정 상황을
주관식 결과로 이월하지 않는다. 이번 변환에서는 모델/SAE/사람 실험을 실행하지 않았다.
행 단위 분할 대신 `split_group_id`로 상황을 묶고, 규칙 일반화 검증은
`template_group_id`와 별도 새 상황을 고려해 설계한다.

## 재생성

저장소 루트에서 실행한다.

```powershell
python scripts/build_cognitive_traps_open_response_20261103.py
python scripts/build_cognitive_traps_open_response_20261103.py --check
```

응답을 채점할 때는 해당 연구자용 JSON과 작성한 응답 CSV를 사용한다.

```powershell
python scripts/score_cognitive_traps_open_response_20261103.py `
  --dataset experiments/assets/cognitive_traps_open_response_v1_20261103/en/core.json `
  --responses filled_responses.csv --output scored_responses.jsonl
```

`correct`, `lure`, `other_incorrect`, `unanswered`, `invalid_format`,
`manual_review`를 구분한다. 검토가 필요한 표현을 자동 오답으로 세지 않는다.
