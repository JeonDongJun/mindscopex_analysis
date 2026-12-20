# CT-OR-9B-RW v1

CT-OR v2-30에서 9B가 원래 clean을 맞힌 feature_discovery 175상황을 출발점으로 만든 영어 주관식 파생 자료다. 한국어와 원본 네 조건은 수정하지 않았다. 전체 설명과 문헌은 [실험 문서](../../../docs/cognitive_traps_9b_rewrite_2026_11_03.md)를 참조한다.

`round0`는 원래 대조군 175입력, `round1/2/3`은 525/525/350 탐색 입력, `verification`은 선별한 175상황의 네 역할 700입력이다. 폴더의 입력은 실행 전 동결 상태를 보존하므로 evaluation_status가 not_run으로 남아 있다. **실행 결과가 연결된 최종 파생 자료는 results/cognitive_traps_9b_rewrite_20261103/report/에 있다.**

- `selected_all_cases.json`: 175상황 × 네 역할. 실패 포함.
- `confirmed_pairs.json`: 29상황 × 네 역할. 두 대조 정답, 후보/중립 안내 문구 모두 함정답.
- `position_robust_pairs.json`: 위 29개 중 질문 뒤 및 그 중립 안내 문구에서도 함정답인 4상황 × 7역할.
- `all_search_candidates.json`: 1,400시도 전체. 25개 의미 기준 제외 시도도 별도 표시해 보존.
- `confirmed_inputs.jsonl`: 모델에 전달할 시스템 메시지/질문만 포함.
- `search_trace.csv`: 실제 부모와 수정, 응답, 의미 적격 여부를 포함한 탐색 이력.

추가 위치 검증 87입력은 results/cognitive_traps_9b_rewrite_20261103/position_ablation/에 별도 동결되어 있다. 총 새 생성은 2,362응답이다. 파생 자료의 네 역할은 원본의 반사실 조건을 대체하지 않으며, 모두 같은 정답을 유지하는 표면 변형이다. 모델 응답으로 선별한 발견용 자료이므로 미사용 상황이나 사람에 대한 일반화율로 쓰면 안 된다.
