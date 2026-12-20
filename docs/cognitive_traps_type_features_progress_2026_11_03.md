> 이 문서는 중간 시점의 기록입니다. [최종 결과](cognitive_traps_type_features_2026_11_03.md)를 참고하세요.

# CT-OR 유형별 공통 feature: 완료 결과와 미완료 범위

2B 전층 SAE에서10유형58개 유형–feature 연결이 검증·재확인 및 복원 기준을 통과했다. 네 모델의160개 원시 층 보조 분석도 완료했다. 전체320개 SAE 중 보존된 것은78개이며,9B의 나머지와27B·35B의 SAE 분석은 미완료다.

- [실제 결과·방법·한계](../results/cognitive_traps_type_features_20261103/interim_report.html)
- [2B 상황·조건·토큰 탐색](../results/cognitive_traps_type_features_20261103/partial_SAE_2B/activation_browser.html)
- [2B 후보 CSV](../results/cognitive_traps_type_features_20261103/partial_SAE_2B/features.csv)
- [네 모델160층 검증 CSV](../results/cognitive_traps_type_features_20261103/supplementary_directions/all160_layer_validation.csv)
- [보조 분석 층 선택·재확인 요약](../results/cognitive_traps_type_features_20261103/supplementary_directions/summary.json)
- [원시 층·확보된 SAE 출력 ZIP](../results/cognitive_traps_type_features_20261103/all_type_feature_raw.zip)

SAE 번호는 정확한 모델·사전 revision·층 안에서만 해석한다. feature의 명명은 연관 유형을 표시할 뿐 의미나 인과 기능을 확정하지 않는다. 일부 예시는 공백이나 채팅 표지에서 주로 활성됐다. 유형마다30상황이 하나의 원형 템플릿을 공유하므로 표현과 추론을 분리하지 못했다.

모델별1,440입력과 총5,760 OFF 응답, 전160층의 BF16 상태, 고정96입력의 전토큰 상태를 로컬에 보존했다. 새 모델 생성은 추가로 하지 않았다. 세 런타임이 사라져 단계별 전달 방식도 시도했으나242개 SAE가 남았다. 정확히 소유한 캐시와 관찰 프로세스만 정리했고 살아 있는 할당이 없음을 확인했다.

임시2B 통계는 원래 고정한 발견 기준을 그대로 사용하고, 후보를 파일로 고정한 후 검증·재확인 빈도를 계산했다. 미완료 연구의 가설 상한480개로 보수적 Holm 보정을 했다. 원래 네 모델 통합 분석은 완료로 표시하지 않았다.

CPU 보조 분석은 별도 사전 고정한 방법이다. 초기 스키마 오류는 어떤 층도 집계하기 전에 수정했고 초기 계획도 보존했다. 발견용 데이터로 유형 평균 방향을 학습하고 검증으로 층을 고른 뒤 네 모델 선택을 고정했다. 저장한 문항별 점수로 재확인 성능을 독립 재집계했다. 보조 방향을 SAE 좌표라고 해석하지 않는다.

다음 실험은 원형 문장 틀을 유형당 여러 개로 늘리고 문장 틀 전체를 분리하는 검증이다. 같은 유형·다른 표현과 다른 유형·같은 어휘/서식을 교차해야 추론 기제에 가까운 feature인지 판단할 수 있다.
