# CT-OR Frontier-Observed v1.1 — 전체 1회 관찰판

원본175상황 중 최소1회 지정 함정답이 관찰된 138상황·12유형을 포함한다. 기존111개에서 추가3차례 수정으로27개를 추가했다. 37개는 미관찰로 남겼다.

근거 수준은 대응 대조 정답108상황, 원대조 정답29상황, 대조 정답 미확정1상황이다. 마지막1개는 함정답 관찰만으로 포함하며 TSP라고 확정하지 않는다.

기본 입력은 대조·함정137쌍(274입력)과 대조 미확정1상황의 함정1개, 총275입력이다. 동일 상황의 추가표현이나 반복관찰을 독립상황으로 세지 않는다.

대조군 확인137상황만 분석할 때는 summary.json의 paired_evaluation_view_path와 SHA를 사용하거나 correct_control_confirmed=true인 입력만 필터링한다. 1회 관찰 기준 전체는 en/core.json이다.

실제 모델에는 question만 전달한다. en/public_inputs.jsonl에는 정답이 없다. oracle과 answer_spec은 모델에 제공하지 않는다.

control_unconfirmed_cases.json에 대조 미확정 문항·함정 실제 응답·대조 진단 응답을 보존한다. 이 사례의 짧은 대조 응답은 수동 판정이 필요한 상태로 유지했다.

세 번의 추가시도에서 새로 관찰한 상황은7·3·17개다. 함정답이 관찰되고 대조 근거가 확보된 상황은 후속 표현 시험을 중단했다. 남은37개는 세 표현을 모두 시험했다.

Terra·Luna(OpenAI standard), DeepSeek V4 Pro0813(Nebius FP8), reasoning OFF. 모든685API응답이 돌아왔고 보고된 reasoning tokens는0이다. 잘림·모호 응답·지정하지 않은 오답을 함정 관찰로 세지 않았다.

사실 문장·정답·oracle·지정 함정답 및 교환 순서를 보존하고, 참인 경쟁 정보와 범위·이중 부정·삽입 위치를 수정했다. 독립 사람 검증이나 문장 구조의 인과적 증명을 주장하지 않는다.

기존 CT-OR v3와 v1, 새137쌍 전용 sealed view는 변경하지 않았다. 전체 실험 결과는 results/cognitive_traps_remaining_search_20261108/complete_summary.json이다. 1회 관찰은 반복 안정성이나 일반적인 실패율을 뜻하지 않는다.
