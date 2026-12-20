# SAE 의미적 토큰 위치 파일럿 — 2026-11-14

Primary 후속 실험과 별도로 규칙 끝(`rule_end`)과 관찰·두 번째 범주 전제 끝(`evidence_end`)을 정확한 영어 문구로 정렬해 시험했다. 두 유형12상황의 대조·함정·반사실36입력에서 두 위치, 전체64층의 잔차를 새로 캡처했다. 72개 위치 중65개는 문자 끝과 토큰 끝이 일치했고,7개는 토크나이저가 문장 끝의 `.)`를 한 토큰으로 묶었다. 해당 토큰의 전체 offset과 문구를 기록했다. 새 baseline36응답은 Primary와 생성 토큰까지36/36동일했고 TSP12/12를 재현했다.

별도 첫 실행은 로컬 캐시에 모델 README·LICENSE가 없다는 오류로 **생성 이전**에 종료됐다. 모델 파일 `allow_patterns`를 Primary와 같게 한 인프라 수정만 기록하고 재실행했다. 최초 코드·계획·오류·시작 기록을 `_initial_cache_error` 파일로 보존했다. 입력·가중치·개입·평가 기준은 바꾸지 않았다.

## 최종 층의 인과 경로 구분

27B의0기준 layer63은 마지막 transformer block이다. 그 **블록 출력 이후**의 이전 규칙·관찰 토큰만 바꾸면, 마지막 입력 토큰의 readout으로 정보를 다시 섞을 후속 block이 없다. 해당 layer의 KV cache도 이미 그 layer의 입력으로 계산됐다. 따라서 이 조건은 구조적으로 출력 변화를 기대할 수 없는 음성대조다.

첫 의미적 위치 파일럿252회 생성은 동결된 상태로 보존했다. 그중 범주 포함 layer63의 oracle와 자연량 벡터 이동은 모두 baseline 생성 토큰과 정확히 동일했다. 이를 “규칙 위치가 중요하지 않다”는 결과로 해석하지 않는다. 별도 계획으로 **실제 layer62 SAE**를 사용한 범주 포함 oracle 진단72회를 추가했다. Layer63의 feature 번호나 벡터를 layer62 SAE feature인 것처럼 재사용하지 않았다. 이 추가 단계는 같은 실행의 전체층 상태·baseline을 그대로 재사용했고 원본 SHA를 기록했다.

## 결과

- **실제 후속 attention 경로가 남아 있는 layer62**에서, 두 유형·두 SAE·두 의미적 위치 모두 전체 잔차·전체 SAE 계수·오차 성분 oracle patch의 평가 함정 교정은 각0/3이었다.
- 조건 방향의 Primary discovery 고정 자연량 SAE 벡터를 layer62의 두 의미적 위치로 옮겼을 때도 각각0/3이었다. 대조와 기준 정답 반사실 손상은0/3이었다.
- 범주 포함 layer63에서 앞쪽 토큰으로 벡터를 옮긴 조건은 구조적 음성대조이며 정답 보존 여부도 baseline과 동일했다.
- 이번 결과는 **시험한 late layer와 두 위치**에서 교정 효과를 보지 못했다는 의미다. 더 이른 층의 의미적 위치, 다른 feature 집합, 여러 위치 동시 개입, 생성 중 개입은 시험하지 않았다.

의미적 위치 주 실험252회와 별도 layer62 추가72회를 실행했다. 같은12상황의 조건 반복이며324개의 새로운 상황이 아니다. Primary564회와 합치면 실제 전체응답888회, 별도 단일토큰 probe606회다. 모든 완료 원본·해시를 회수한 후 소유 A100 런타임 `ctor-sae1114`를 종료했다.

## 산출물

- 통합 의미적 위치 결과: `results/ct_or_sae_semantic_20261114/report/summary.json`
- Oracle 전체표: 같은 폴더의 `oracle_semantic.csv`
- 고정 벡터 대조·함정·반사실: 같은 폴더의 `steering_summary.csv`, `paired.csv`
- 위치 정렬 원본: `results/ct_or_sae_semantic_20261114/recovered/token_alignment_audit.json`
- 별도 layer62 원본: `results/ct_or_sae_semantic_l62_20261114/recovered/run/`
