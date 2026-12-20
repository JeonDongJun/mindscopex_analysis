# 현재 CT-OR 데이터

프론티어에서 실제 함정답이 관찰된 문항을 분석할 때는 **CT-OR Frontier-Observed v1.1**을 사용한다. 원본 175상황 중 138상황·12유형이며, 대조·함정137쌍과 대조 미확정 상황의 함정1개로 총275입력이다. 108상황은 대응 대조군 정답까지 관찰됐고, 29상황은 원대조군 기준 탐색 관찰, 1상황은 함정답만 확인된 관찰이다. 대조 정답이 필요한 분석에서는 correct_control_confirmed=true인137상황만 사용한다. 포함 기준은 1회 이상 관찰이며 반복 안정성을 뜻하지 않는다.

이번 추가 실험은 남은64상황에 새 표현을 최대3개씩 시험했다. 1·2·3차에서 각각7·3·17상황을 새로 관찰해 총27상황을 추가했고, 37상황은 세 번 모두 함정답이 관찰되지 않아 중단했다. 대조 미확정1상황을 미관찰로 세지 않는다. 과거 v1과 이번137쌍 전용 sealed view는 별도로 보존했다.

현재 문항은 **v1.1.0**으로 고정해 [버전 이력](../experiments/datasets/ct_or_frontier_observed_versions.json)과 [버전별 SHA 기록](../experiments/datasets/releases/ct_or_frontier_observed/v1.1.0.json)을 관리한다. [유형 설명·데이터 카드·Qwen 결과](ct_or_frontier_observed_v1_1_20261108.md)에 상세 내용을 기록했다. Qwen의 새 결과는 선별 당시 프론티어 관찰이나 문항을 소급해 바꾸지 않는다.

현재 고정138상황을 Qwen3.5 2B·9B·27B·35B-A3B에서 OFF로 검증한1,104응답의 TSP 수는 각각13·41·25·24다. 2B는 native BF16 L4,9B·27B는 hosted BF16,35B-A3B는 hosted FP8이므로 순수 크기 효과로 비교하지 않는다. [실제 질문·응답 탐색기](../results/ct_or_observed_qwen_20261108/report/report.html), [노션 데이터 카드와 결과](https://app.notion.com/p/4120df7843fe81a782bce777dc457dba)에 저장했다.

후속 [잔차 patching·steering 교정 실험](ct_or_observed_causal_20261108.md)은 네 모델 모두 pinned native BF16 G4·OFF로 다시 실행했다. 기존 모델별 TSP13·41·25·24쌍 중12·40·25·20쌍이 재현됐다. 미리 분리한 평가용에서 대조 정답을 유지한 steering 교정은2B0/4·9B5/18·27B8/12·35B-A3B6/8이었다. 27B는 평가용 대조·반사실12개 모두 정답을 유지했다. 이 실험은 SAE 개별 feature가 아닌 유형별 대조−함정 residual 방향과 한 토큰의 상태 이식이다. [개입 전후 실제 답](../results/ct_or_observed_causal_20261108/report/report.html)과 [전층 발견용 readout](../results/ct_or_observed_causal_20261108/report/all_layer_discovery_readout.png)을 별도 보존했다.

- [현재 프론티어 선별판 포인터](../experiments/datasets/ct_or_frontier_observed_current.json)
- [실제 선별 문항과 관찰 응답](../experiments/assets/cognitive_traps_frontier_observed_v1_1_20261108/complete_release/examples.html)
- [데이터셋 ZIP](../results/CT_OR_Frontier_Observed_v1_1_final_20261108.zip)
- [175상황 전체의 관찰·대조 확인·추가 시도 수](../results/cognitive_traps_remaining_search_20261108/all_175_observation_status.csv)
- [추가 실험의 전체 요약](../results/cognitive_traps_remaining_search_20261108/complete_summary.json)
- [대조 미확정1상황의 문항과 실제 응답](../experiments/assets/cognitive_traps_frontier_observed_v1_1_20261108/complete_release/control_unconfirmed_cases.json)

**CT-OR v3**는 원본 175상황 풀로 보존한다. 12유형·4표현의700주 입력이며, 진단 표현까지 포함하면962입력이다. 과거 SAE·steering 결과는 해당 원본 데이터 버전에 대한 결과다.

- [정식 데이터·유형별 문항·실제TSP 예시](cognitive_traps_v3_2026_11_05.md)
- [현재 데이터 포인터](../experiments/datasets/ct_or_current.json)
- [프론티어 모델 reasoning OFF 검증](cognitive_traps_v3_frontier_OFF_2026_11_05.md)
- [정식 v3의 실제 TSP에서 찾은 전 층 SAE 후보](cognitive_traps_v3_TSP_features_2026_11_05.md)
- [현재 프론티어 실험 설정: Terra·Luna·DeepSeek V4 Pro 0813, OFF, 함정 표현 중심 탐색](../experiments/ct_or_frontier_current.json)
- [2026-11-07 프론티어 반복 탐색 결과와 실제 TSP 문항](../results/cognitive_traps_frontier_trap_search_20261107/combined_report.html)
- [제공 경로를 구분한 전체 질문·응답 CSV](../results/cognitive_traps_frontier_trap_search_20261107/combined_all_questions_answers.csv)

새 실험은 사용 목적에 맞는 포인터의 경로·SHA를 고정한다. 프론티어 선별판은 ct_or_frontier_observed_current.json, 원본 상황 풀은 ct_or_current.json을 사용한다. 과거의 동결 실행과 sealed 결과는 변경하지 않는다. 전 층 TSP 검색은 같은 문항의 legacy ID로 실행하고 정식 v3 대응표로 연결한다. 선별판의 새 표현을 정식 v3 원문에 소급해 덮어쓰지 않는다.
