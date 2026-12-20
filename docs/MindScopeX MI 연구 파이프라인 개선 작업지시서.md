# MindScopeX MI 연구 파이프라인 개선 작업지시서

## 1. 작업 목적

현재 `mindscopex_analysis` 저장소의 연구 파이프라인을 최근 2025~2026년 Mechanistic Interpretability 연구 흐름에 맞게 보강한다.

현재 연구 질문은 다음과 같다.

> LLM이 직관적이지만 잘못된 답(lure)을 선호할 때, 이에 대응하는 내부 activation / SAE feature를 찾을 수 있는가?  
> 그리고 해당 representation이 실제로 lure 선택에 인과적으로 기여하는가?

현재 파이프라인의 큰 구조는 유지한다.

```text
behavioral phenomenon
→ SAE feature discovery
→ null comparison
→ held-out causal intervention
→ control/counterfactual specificity
→ behavioral readout
```

다만 최근 MI 연구 기준에서 다음 문제를 우선적으로 보완한다.

1. SAE의 **실제 sparse activation**과 raw preactivation을 구분할 것
2. 발견된 feature가 lexical/template/position artifact인지 적극적으로 falsify할 것
3. single feature뿐 아니라 **feature module / coactivation** 가능성을 검토할 것
4. reasoning을 마지막 prompt token의 정적 representation이 아니라 **시간에 따른 activation trajectory**로 분석할 수 있게 할 것
5. cross-layer redundancy와 self-repair를 현재 multi-site 실험보다 더 엄밀하게 검증할 것
6. SAE feature의 안정성 및 reproducibility를 평가할 것

---

# 2. 저장소

대상 저장소:

```text
JeonDongJun/mindscopex_analysis
```

기존 구조와 API를 최대한 유지한다.

주요 관련 파일:

```text
src/mindscopex_analysis/qwen_scope.py
src/mindscopex_analysis/research.py
src/mindscopex_analysis/effects.py

experiments/jobs/research_experiments.py
experiments/jobs/feature_diagnostics.py
experiments/jobs/multisite_ablation.py

docs/study_design.md
docs/metrics_guide.md
docs/qwen_scope_sae_catalog.md
docs/datasets.md
```

기존 notebook은 exploratory 용도로 유지하고, 논문에 사용되는 실험은 가능하면 `experiments/jobs/`의 reproducible batch job으로 구현한다.

기존 테스트를 깨지 않는 것을 원칙으로 한다.

---

# 3. 전체 우선순위

## P0 — 반드시 먼저 처리

```text
P0-1. Qwen-Scope SAE sparse activation 정확성 검증
P0-2. selection-aware / peer-feature null을 main study로 승격
```

P0 결과가 확인되기 전까지 새로운 lure feature에 대한 강한 causal claim은 하지 않는다.

---

## P1 — 논문 핵심 보강

```text
P1-1. lexical/template/semantic falsification
P1-2. feature coactivation / module 분석
P1-3. reasoning activation trajectory
P1-4. cross-layer matched feature + conditional co-ablation
```

---

## P2 — robustness

```text
P2-1. K50 vs K100 SAE consistency
P2-2. feature reproducibility / sibling stability
P2-3. free-generation secondary behavioral validation
```

---

# 4. P0-1 — SAE sparse activation 정확성 수정

## 문제

현재 `qwen_scope_feature_values()`는 특정 feature에 대해 다음 값을 반환한다.

```python
x @ W_enc.T + b_enc
```

그러나 Qwen-Scope SAE는 Top-K sparse SAE이므로 실제 SAE code에서는 해당 feature가 Top-K에 포함되지 않으면 activation이 `0`이어야 한다.

현재 다음 경로에서 raw preactivation이 실제 activation처럼 사용될 가능성이 있다.

```text
discover_generalizing_feature()
aggregate_feature_effect()
control_specificity_rows()
```

즉 한 문항에서 후보 feature가 Top-K에 있었더라도 다른 문항에서는 Top-K 밖인데 raw preactivation을 이용해 ablation이 발생할 수 있다.

---

## 구현 요구

`qwen_scope.py`에 다음 두 개념을 명확히 분리한다.

### A. raw preactivation

예:

```python
qwen_scope_feature_preactivations(...)
```

역할:

```text
x @ W_enc.T + b_enc
```

결과에 Top-K sparsification을 적용하지 않는다.

---

### B. actual sparse activation

예:

```python
qwen_scope_sparse_feature_values(...)
```

동작:

```text
1. encoder preactivation 계산
2. checkpoint의 top_k 적용
3. Top-K feature 외에는 0
4. 요청한 feature_ids의 sparse activation 반환
```

효율 때문에 전체 `(token × d_sae)` dense sparse matrix를 만들 필요는 없다.

가능하면:

```text
TopK values + indices
→ 요청 feature id와 index matching
→ 해당 feature만 scatter/gather
```

방식으로 구현한다.

---

## 기존 코드 변경

다음 함수들은 causal intervention에 사용하는 `feature_value`를 반드시 **actual sparse activation**으로 사용하도록 변경한다.

```text
_feature_activation()
aggregate_feature_effect()
discover_generalizing_feature()
control_specificity_rows()
```

반면 diagnostic 용 raw preactivation이 필요한 곳은 explicit API를 사용한다.

---

## reference equivalence test 추가

Qwen-Scope 공식 model card / reference encoding과 local implementation이 동일한지 확인하는 테스트를 추가한다.

테스트 예시:

```text
random residual 또는 실제 residual 10개
→ official/reference TopK encode
→ local encode
```

비교 대상:

```text
top-k feature ids
top-k values
sparse selected feature values
```

허용 오차는 dtype을 고려해 설정한다.

가능하면 다음 테스트 이름 사용:

```text
test_qwen_scope_topk_matches_reference
test_sparse_feature_value_is_zero_outside_topk
```

---

## Acceptance criteria

다음 조건을 모두 만족해야 한다.

```text
[ ] Top-K 밖 feature의 sparse activation = 0
[ ] Top-K 안 feature 값은 reference implementation과 일치
[ ] discover_generalizing_feature에서 실제 sparse activation 사용
[ ] 기존 tests 전부 통과
[ ] 새 unit test 추가
```

---

# 5. P0-2 — Null model 강화 및 main study 통합

현재 `feature_diagnostics.py`에는 좋은 null들이 이미 구현되어 있다.

```text
Gaussian matched-norm direction
active SAE peer decoder direction
empirical percentile
selection-aware max-of-k bootstrap
```

반면 `research_experiments.py`의 main discovery에서는 상대적으로 약한 null을 사용하고 있다.

이 강한 null을 diagnostic 전용으로 두지 말고 main feature discovery의 확인 단계로 승격한다.

---

## 목표

feature selection과 null evaluation을 다음처럼 분리한다.

```text
Discovery split

candidate feature search
        ↓
top M candidate
        ↓
peer-feature / Gaussian null
        ↓
selection-adjusted statistic
        ↓
winner 결정
```

---

## 중요한 원칙

기존처럼

```text
후보 40개 × 여러 layer를 검색
→ 가장 좋은 feature 선택
→ single random-direction distribution과 비교
```

하지 않는다.

검색 자체의 winner's curse를 반영한다.

---

## 최소 출력

`discover_features.csv`에 가능하면 다음 추가:

```text
feature_id
layer
mean_margin_delta
frac_positive
active_in_cases

gaussian_percentile
peer_feature_percentile
selection_adjusted_percentile
selection_adjusted_p
```

가능하면 Gaussian z-score는 diagnostic 용으로만 유지하고 headline statistic은 empirical percentile 또는 empirical p-value를 사용한다.

---

## peer null

단순 Gaussian vector 외에 같은 layer에서 실제로 활성화되는 다른 SAE feature decoder를 null로 사용한다.

조건:

```text
same layer
similar activation frequency 또는 active feature pool
norm matched
same intervention mode
same held/discovery items
```

---

## Acceptance criteria

```text
[ ] feature winner 선택 시 검색 규모를 반영한 null 사용
[ ] Gaussian null과 SAE peer-feature null 둘 다 기록
[ ] headline 결과는 empirical statistic 사용
[ ] 기존 study config에서 on/off 가능
[ ] diagnostic 코드와 중복되는 logic은 reusable primitive로 src/로 이동
```

중복 구현을 피한다.

---

# 6. P1-1 — Lure feature falsification suite

목적:

> 발견한 feature가 진짜 lure 구조를 나타내는가, 아니면 단순 단어/숫자/포맷/위치 feature인가?

새 job을 추가하거나 기존 `feature_diagnostics.py`를 확장한다.

추천 이름:

```text
feature_falsification
```

또는

```text
lure_feature_falsification
```

---

## F1. Lexical injection control

실제 reasoning lure가 없는 문장에 lure 관련 surface token만 넣는다.

예:

```text
실제 hostile:
직관적인 오답을 유발하는 CRT 문제

lexical-only:
동일 숫자 / 동일 핵심 단어 / 동일 답 후보를 포함하지만
추론 conflict는 없는 문장
```

측정:

```text
feature activation
Top-K firing rate
decoder projection
```

판정:

```text
hostile ≫ lexical-only
```

여야 lure-specific 주장에 유리하다.

---

## F2. Template control

현재 저장소에서 이미 사용하는

```text
Question ...
Answer:
```

형식 자체에 반응하는 feature인지 검증한다.

같은 answer template을 가지지만 전혀 다른 task를 사용한다.

기존 `feature_diagnostics.py`의 reference dataset 검사를 확장해도 된다.

측정:

```text
last prompt token activation
Answer: token activation
전체 position profile
```

---

## F3. Semantic paraphrase invariance

동일한 lure 구조를 표면형만 크게 바꾼 paraphrase에서 측정한다.

목표:

```text
surface form 변화
→ lure structure 유지
→ feature/module activation 유지
```

가능하면 pair_id 기반으로 hostile/paraphrase를 묶는다.

---

## F4. Lure-free vocabulary-matched control

최대한 동일한:

```text
숫자
엔티티
답변 문자열
문장 길이
template
```

를 유지하면서 lure 관계만 제거한다.

matched control이 있는 dataset은 우선 재사용한다.

---

## F5. False positive / false negative audit

feature activation threshold를 정한 뒤:

```text
hostile인데 feature 안 켜짐 → false negative
control인데 feature 켜짐 → false positive
```

사례를 자동 수집한다.

출력:

```text
falsification_errors.json
```

각 case에서:

```text
prompt
condition
feature activation
rank
margin
```

을 기록한다.

---

## Acceptance criteria

```text
[ ] hostile vs lexical-only
[ ] hostile vs template control
[ ] paraphrase invariance
[ ] hostile vs lure-free matched control
[ ] false-positive / false-negative examples 저장
```

---

# 7. P1-2 — Single feature에서 feature module로 확장

최근 MI에서는 하나의 SAE feature보다 coactivation되는 feature 집합이 의미적 단위를 더 잘 나타낼 수 있으므로 이를 추가 분석한다.

기존 single-feature pipeline은 유지한다.

새 분석을 parallel path로 추가한다.

---

## 데이터

discovery split의 hostile prompts에서 특정 layer의 sparse activation을 수집한다.

형태:

```text
cases × active SAE features
```

dense 80K matrix를 저장할 필요는 없다.

sparse representation 사용.

---

## coactivation graph

feature pair에 대해 다음 중 하나 이상의 metric 사용:

```text
Jaccard co-firing
conditional activation probability
correlation on nonzero values
PMI-like coactivation score
```

초기 구현은 단순한 Jaccard + activation correlation 정도면 충분하다.

---

## clustering

과도한 알고리즘 추가는 피하고 먼저 간단하게 구현한다.

예:

```text
graph connected components
community detection
hierarchical clustering
```

어떤 알고리즘을 쓰든 config로 조절 가능하게 한다.

---

## candidate module 선정

module score는 적어도 다음을 반영한다.

```text
hostile activation frequency
held-out generalization
single feature causal score
coactivation coherence
control specificity
```

---

## module intervention

비교해야 하는 조건:

```text
baseline

best single feature ablation

top-k individual features independently

joint module ablation
```

joint intervention은 한 forward pass에서 여러 direction을 제거할 수 있는 기존 `EditSite` / multi-site infrastructure를 재사용한다.

---

## 핵심 결과

다음 질문에 답할 수 있어야 한다.

```text
single feature effect
vs
joint module effect
```

그리고 random module null과 비교한다.

random module은 가능하면:

```text
same number of features
same layer
similar activation frequencies
norm matched
```

조건으로 만든다.

---

## 출력

추천:

```text
coactivation_edges.csv
feature_modules.json
module_ablation.csv
```

---

# 8. P1-3 — Reasoning activation trajectory

현재 연구의 중요한 한계는 주 causal 분석이 주로 마지막 prompt token을 이용한다는 것이다.

이 경우 확인하는 것은:

```text
answer 직전 representation
```

이지 reasoning 과정 전체는 아니다.

이를 보완할 experimental path를 추가한다.

---

## 목적

다음 가설 검증:

```text
lure를 처음 읽을 때
→ lure-related activation 증가

reasoning / deliberation 동안
→ conflict 또는 verification representation 등장

최종 답 직전
→ lure activation 감소 또는 correct-support activation 증가
```

---

## 최소 두 조건

동일 모델에서 가능한 경우:

```text
NoThinking
Thinking
```

또는 이에 준하는:

```text
direct answer
CoT / deliberation
```

조건을 사용한다.

---

## 측정 token

모든 토큰을 분석해도 되지만 처음에는 key position 기반으로 구현한다.

```text
1. lure cue token 또는 span
2. final prompt token
3. early reasoning token
4. middle reasoning token
5. late reasoning token
6. final answer 직전 token
```

reasoning text를 이미 생성한 경우 `<think>...</think>` parser를 재사용한다.

---

## token 선택 방식

처음에는 단순 quantile 방식 허용:

```text
thinking 0%
thinking 25%
thinking 50%
thinking 75%
thinking 100%
```

추후 다음과 같은 semantic marker를 보조적으로 분석할 수 있다.

```text
wait
however
but
actually
therefore
reconsider
```

marker 기반 분석은 영어 prompt에만 의존하지 않도록 optional로 둔다.

---

## 측정 대상

최소:

```text
winner feature activation
winner module aggregate activation
lure margin
correct/lure output projection
```

가능하면 layer별 trajectory도 기록한다.

---

## 주요 비교

```text
NoThinking lure activation trajectory
vs
Thinking lure activation trajectory
```

관심 패턴:

```text
초기 activation 비슷
→ Thinking에서 후반 suppression
```

---

## 출력

```text
reasoning_trajectory.csv
```

예상 컬럼:

```text
case_id
condition
token_phase
token_index
layer
feature_id
activation
is_topk
margin_if_readout_available
```

---

# 9. P1-4 — Cross-layer matched feature + conditional co-ablation

현재 `multisite_ablation.py`에서는 한 layer의 feature decoder direction을 이웃 layer에 그대로 transplant해 테스트한다.

이 실험은 diagnostic으로 유지한다.

그러나 stronger claim을 위해서는 각 layer에서 대응되는 feature를 먼저 찾는다.

---

## cross-layer sibling search

기준 feature:

```text
layer L
feature F
```

주변 layer에서 candidate sibling을 찾는다.

score는 다음을 조합한다.

```text
decoder cosine similarity
activation correlation across same cases
hostile/control specificity correlation
causal effect sign consistency
```

단순 decoder cosine만으로 matching하지 않는다.

---

## 출력

```text
cross_layer_siblings.csv
```

예:

```text
source_layer
source_feature
target_layer
target_feature
decoder_cosine
activation_corr
effect_corr
combined_score
```

---

## conditional co-ablation

다음 조건을 비교한다.

```text
clean

A only
B only
A+B

random A
random B
random A+B
```

여기서 A/B는 cross-layer sibling이다.

단순 additivity를 주장하지 않는다.

현재 multi-site code의 difference-in-differences 접근을 유지한다.

---

## self-repair 확인

A를 제거한 뒤 B 또는 downstream sibling activation이 증가하는지 측정한다.

예:

```text
clean B activation
vs
A ablation 후 B activation
```

증가하면 compensation/self-repair 후보로 본다.

---

# 10. P2-1 — K50 vs K100 SAE robustness

Qwen-Scope에서는 동일 모델에 K50/K100 SAE가 존재하는 경우가 있다.

27B 기준:

```text
W80K K50
W80K K100
```

를 비교한다.

---

## 목적

특정 lure feature ID의 exact 일치를 요구하지 않는다.

비교할 것은:

```text
semantic/functionally corresponding feature 존재 여부
causal effect 방향
layer localization
module-level effect
```

---

## 대응 feature 매칭

가능하면:

```text
decoder cosine
activation correlation
behavioral effect correlation
```

을 사용한다.

---

# 11. P2-2 — Feature stability / reproducibility

가능한 범위에서 다음 perturbation에 대한 robustness를 저장한다.

```text
train/test split seed
candidate subset
K50/K100
prompt paraphrase
dataset
model scale
```

정확한 feature ID consistency보다는 functional consistency를 우선한다.

---

# 12. P2-3 — Free-generation secondary validation

현재 constrained binary-choice generation은 main behavioral endpoint로 유지한다.

이는 좋은 controlled measurement이므로 제거하지 않는다.

추가로 optional free generation을 구현한다.

---

## free generation

```text
prompt
→ ordinary greedy 또는 fixed decoding
→ 자유 응답
→ answer parser / judge
```

분류:

```text
correct
lure
other
ambiguous
```

Main 결과:

```text
constrained behavioral choice
```

Secondary 결과:

```text
unconstrained generation
```

으로 구분한다.

---

# 13. 통계 원칙

가능하면 단순 Gaussian assumption에 의존하지 않는다.

작은 sample에서는:

```text
bootstrap CI
paired permutation
sign-flip randomization
empirical percentile
```

을 우선한다.

---

## train/test

feature selection에 사용한 데이터로 effect size를 보고하지 않는다.

```text
train/discovery
→ feature/module/hyperparameter selection

held-out
→ causal effect reporting
```

을 유지한다.

---

## coefficient selection

steering coefficient 역시 가능하면 discovery split에서 고르고 held-out에서 고정 적용한다.

held-out 결과를 보고 coefficient를 다시 선택하지 않는다.

---

# 14. Metric 정의 정리

기존:

```text
margin = logprob(lure) - logprob(correct)
```

유지.

```text
margin_delta = baseline_margin - intervened_margin
```

유지.

단, 결과 해석 시 반드시 다음을 분해한다.

```text
correct_logprob_delta
lure_logprob_delta
```

feature 제거가 lure를 억제한 것인지, 전체 모델을 망가뜨린 것인지 구분한다.

---

# 15. 구현 구조 권장

연구 logic을 job 파일에 직접 중복 구현하지 않는다.

재사용 가능한 primitive:

```text
src/mindscopex_analysis/
```

로 이동한다.

예:

```text
sparse SAE activation
null sampling
selection adjustment
feature matching
coactivation graph
trajectory extraction
randomization tests
```

Job:

```text
experiments/jobs/
```

은 config parsing + orchestration + artifact writing 역할 위주로 유지한다.

---

# 16. 새 job 제안

최종적으로 다음 정도의 job 구성을 권장한다.

```text
research_experiments.py
    기존 main causal study

feature_diagnostics.py
    degeneracy / output geometry / position

feature_falsification.py
    lexical / template / paraphrase / matched-control

feature_modules.py
    coactivation + module intervention

reasoning_trajectory.py
    Thinking / NoThinking activation trajectory

multisite_ablation.py
    cross-layer / self-repair
```

필요하면 일부는 기존 job에 합쳐도 된다.

파일 개수를 늘리는 것 자체가 목적은 아니다.

---

# 17. Config 원칙

모든 큰 실험 변수는 TOML에서 설정 가능하게 한다.

예:

```toml
[falsification]
lexical_control = true
template_control = true
paraphrase = true

[module]
min_active_cases = 3
edge_threshold = 0.3
max_features = 50

[trajectory]
phases = 5

[null]
gaussian_draws = 200
peer_draws = 200
selection_adjusted = true
bootstrap = 20000
```

magic number를 코드에 박지 않는다.

---

# 18. 산출물 provenance

각 run manifest에 최소 다음을 기록한다.

```text
git commit SHA
model id
SAE repo id
SAE K
dataset id
dataset checksum/version
split seed
feature selection parameters
layers searched
candidate count
null size
intervention mode
coefficient
dtype
GPU
```

현재 manifest 시스템을 재사용한다.

---

# 19. 테스트

새 functionality는 모델 다운로드 없이 가능한 logic을 unit test로 최대한 분리한다.

반드시 테스트할 것:

```text
Top-K sparse value
feature outside Top-K = 0
selection-adjusted null
coactivation graph
cross-layer matching score
trajectory phase slicing
sign-flip / permutation statistic
```

모델-dependent test는 optional integration test로 분리한다.

---

# 20. 기존 동작 보존

다음 command가 계속 동작해야 한다.

```bash
make lint
make test
make smoke
```

기존 notebook API와 experiment config를 가능한 한 깨지 않는다.

Breaking change가 필요한 경우 backward-compatible wrapper를 우선한다.

---

# 21. 문서 갱신

구현 후 다음 문서를 갱신한다.

```text
docs/study_design.md
docs/metrics_guide.md
docs/qwen_scope_sae_catalog.md
```

특히 `study_design.md`에는 연구 claim level을 구분해서 명시한다.

---

## Claim level 1 — Activation association

```text
feature is associated with lure condition
```

## Claim level 2 — Generalizing representation

```text
feature generalizes across held-out lure cases
and survives falsification controls
```

## Claim level 3 — Causal feature

```text
intervention changes lure preference
on held-out cases
```

## Claim level 4 — Lure mechanism/module

```text
feature/module passes lexical/template controls,
counterfactual sign flip,
cross-layer and behavioral tests
```

각 실험이 어느 claim을 지지하는지 documentation에 명시한다.

---

# 22. 중요한 연구 해석 제한

다음 표현은 증거 없이 사용하지 않는다.

```text
"the reasoning feature"
"the model's intuition neuron"
"the feature responsible for reasoning"
```

대신 단계별로:

```text
lure-associated feature
lure-sensitive feature
causally lure-supporting feature
lure-related feature module
```

처럼 사용한다.

---

# 23. 권장 작업 순서

코딩 에이전트는 한 번에 모든 기능을 구현하지 말고 다음 순서로 진행한다.

## Phase A

```text
1. 현재 qwen_scope activation path audit
2. sparse activation 수정
3. reference equivalence test
4. 전체 unit test
```

Phase A가 완료되면 기존 2B smoke study가 정상인지 확인한다.

---

## Phase B

```text
1. null primitive refactor
2. peer-feature null
3. selection-adjusted empirical null
4. research_experiments에 통합
```

---

## Phase C

```text
1. feature falsification suite
2. lexical/template/paraphrase controls
3. false-positive/false-negative report
```

---

## Phase D

```text
1. feature coactivation collection
2. module discovery
3. module joint ablation
4. random-module null
```

---

## Phase E

```text
1. reasoning trajectory extraction
2. Thinking vs NoThinking
3. feature/module temporal plot data 생성
```

---

## Phase F

```text
1. cross-layer sibling matching
2. conditional co-ablation
3. self-repair activation measurement
```

---

# 24. 각 Phase 완료 보고 형식

각 Phase 종료 시 다음 형식으로 결과를 보고한다.

```text
## Changed
- 수정 파일
- 추가 파일

## Why
- 어떤 방법론적 문제를 해결했는지

## Tests
- 실행한 명령
- 결과

## Research impact
- 기존 결과의 해석이 어떻게 바뀌는지

## Remaining risks
- 아직 해결하지 않은 문제
```

특히 기존 winner feature가 사라지거나 효과가 줄더라도 이를 숨기거나 기존 결과를 보존하려고 구현을 왜곡하지 않는다.

---

# 25. 연구상 가장 중요한 원칙

이번 작업의 목표는 **lure feature를 반드시 찾아내는 것**이 아니다.

목표는:

> 현재 발견한 representation이 실제로 lure-related causal mechanism인지, 아니면 SAE/position/template/output-geometry artifact인지 구별할 수 있는 실험 시스템을 만드는 것.

따라서 stronger controls 이후 기존 feature가 기각되는 것도 정상적인 연구 결과로 취급한다.

최종적으로 시스템은 다음 세 결과를 모두 표현할 수 있어야 한다.

```text
A. robust causal lure feature 발견

B. single feature는 없지만 distributed module 발견

C. 기존 feature가 artifact로 falsify됨
```

세 경우 모두 유효한 연구 결과다.