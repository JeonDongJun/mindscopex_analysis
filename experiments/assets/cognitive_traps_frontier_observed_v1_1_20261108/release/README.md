# CT-OR Frontier-Observed v1.1



기존 v1의 111상황을 보존하고, 남은64상황에 최대3개 새 표현을 순차 시험해 26상황을 추가했다. 최종 137상황·274입력·12유형이다.

동일 정보·질문의 대응 대조 정답까지 관찰된 상황은 108개, 원대조군 기준 탐색 관찰은 29개다. 나머지 38상황은 별도 목록에 보존했다.

상황마다 새 표현은 최대3개다. 동일 표현을 여러 모델에 넣은 호출 수를 표현 시도 수나 독립 상황 수로 세지 않는다. 함정답 관찰로 포함된 뒤에는 새 표현을 시험하지 않았다.

Terra·Luna는 OpenAI standard, DeepSeek V4 Pro0813은 Nebius FP8, reasoning OFF로 실행했다. 제공 경로는 관찰쌍 내에서 혼합하지 않았다. 샘플링은 제공자 기본값이며 결정론적 실행을 주장하지 않는다.

한 번의 관찰을 포함 기준으로 삼았으며 반복 재현성이나 문장 구조의 인과적 증명을 뜻하지 않는다. 적응적 탐색 집합이므로 일반적인 실패율을 추정하는 평가 집합으로 쓰지 않는다.

original oracle·gold·designated lure 및 사실 문장을 보존했다. 추가 요약은 원 사실에서 성립하는 정보다. 독립 사람 검증은 수행하지 않았다.

en/core.json은 정답·oracle이 포함된 연구 데이터다. 모델 입력에는 question만 전달한다. 정답을 뺀 입력 목록은 en/public_inputs.jsonl이다.

primary_pairs.csv는 상황당 대표 C/T쌍, observed_variants.json은 모든 관찰 표현, observation_evidence.json은 실제 응답과 generation ID, examples.html은 문항 탐색기다.

all_175_membership.json에는 전체 원본 상황의 상태가 있다. 실험의 all_175_status.csv에는 추가 시도 수, 함정 응답 수가 있다. 대응 대조를 확인하지 못한 trap-only 관찰은 paired 데이터에 넣지 않는다.

원본 CT-OR v3, v1 sealed 데이터·실험·ZIP은 변경하지 않았다. 현재 포인터는 experiments/datasets/ct_or_frontier_observed_current.json이다.

이번 새 실행 근거는 results/cognitive_traps_remaining_search_20261108, 이전 근거는 results/cognitive_traps_observed_expansion_20261108 및 그 안에서 참조한 과거 실행에 있다.
