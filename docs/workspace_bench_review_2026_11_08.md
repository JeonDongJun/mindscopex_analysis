# WorkspaceBench 저장소 분석

검토일: 2026-11-08, Asia/Seoul. 대상은 [camila-blank/workspace-bench](https://github.com/camila-blank/workspace-bench)의 커밋 [`c92fef97e1140f2a04a47021eb23e87a83b34016`](https://github.com/camila-blank/workspace-bench/tree/c92fef97e1140f2a04a47021eb23e87a83b34016)이다. 커밋 시각은 2026-11-08 10:57:56 KST. 패키지 버전은 1.2.0이다. 저장소가 계속 바뀌므로 아래의 ‘현재’는 이 커밋을 뜻한다.

**핵심 판단:** WorkspaceBench는 LLM이 문제를 얼마나 잘 푸는지를 재는 일반 능력 benchmark보다, **LLM의 내부 활성값을 읽는 도구가 아직 출력되지 않은 정보를 얼마나 충실하게 복원하는지**를 평가하는 도구 benchmark다. TSP와 동일한 데이터셋은 아니지만, 관찰 대상의 행동을 먼저 검증하고, 잘못된 해석·표면 지름길·평가자 추론을 구분하려는 설계는 참고할 가치가 크다. 현재 저장소의 점수 계약과 9월 발표 그림의 수치를 동일한 실험으로 취급하면 안 된다.

## 검토·검산 범위

- GitHub 연결 도구로 README·registry·producer·평가 문서를 확인했다. 일부 큰 JSON은 연결 도구가 빈 내용을 반환해, 고정 커밋의 raw 파일을 별도로 내려받았다.
- 소스·은행·문서 102파일, 21,192,723바이트를 보존하고 Git blob SHA를 전부 검증했다. [소스 수집 기록](../_workspace/workspace_bench_review_20261108/source_receipt.json).
- 평가 패키지를 실행하거나 API/GPU 실험을 재현하지 않았다. 저장된 judge 점수는 기존 결과이며 새 측정이 아니다. 공식 전체 테스트도 실행하지 않았다.
- 별도 표준 라이브러리 코드로 120개 연산 체인의 정답·중간값, 596개 산술식의 최종 정답을 재계산했다. 이 범위에서 불일치는 없었다. 위험한 코드 프로그램은 실행하지 않았다.
- 64개 buggy/clean 쌍, 22개 agentic/twin 쌍의 대칭 연결과 역할 관계 46쌍의 양방향 구성을 확인했다. [독립 검산 코드](../_workspace/workspace_bench_review_20261108/audit.py), [검산 결과](../_workspace/workspace_bench_review_20261108/audit.json).

## 1. 무엇을 읽고 무엇을 채점하나

원래 모델은 기본적으로 Qwen3.6-27B다. `produce/backend.py`는 decoder block 출력 뒤의 residual stream을 읽는다. 층 번호는 모델 block의 0기반 인덱스다. 한 토큰·한 층의 residual 벡터가 reader의 입력이다. 보통 층 격자는 L20, L24, …, L60의 11개이며, 전체 층 읽기와 family별 별도 위치가 있다.

```text
고정 문항 + 토큰화·렌더·읽기 위치 계획
                  ↓
           원래 LLM의 forward pass
                  ↓
       각 (문항, 층, 토큰 위치)의 residual
                  ↓
          Lens가 토큰 목록 또는 설명 생성
                  ↓
       문항별 근거 추출·요약 → family별 채점
                  ↓
          기준선·누락·불확실성·버전과 함께 보고
```

`cell`은 `(item, layer, position)`이고 그 안에 여러 readout sample이 있을 수 있다. `arm`은 특정 lens/checkpoint를 사용한 실행이다. 따라서 층·토큰·샘플을 더 읽었다고 독립 문항 수가 증가하지 않는다. ‘global workspace’는 여기서 중간 수치, 관계, 모델 자신의 선택 등 forward pass 중의 정보를 가리키는 연구용 표현이다.

예를 들어 `Compute (271 - 322) * 14`에서 모델은 최종 답만 출력하게 한다. Reader가 residual로부터 중간값 -51을 드러내는지 본다. **단, 수학적으로 필요한 중간값과 모델이 실제 사용한 계산 경로는 같다고 보장되지 않는다.** 최종 답을 안정적으로 맞히는 gate는 이 간극을 줄이지만 완전한 내부 정답 증명은 아니다.

## 2. Lens 종류와 SAE·patching과의 관계

현재 내장 producer의 `method`는 다섯 종류다. 발표에는 SAE·Tuned lens·Patchscopes·Template lens 등 더 많은 비교 arm이 있지만, 현재 `produce/methods.py`가 모두 내장 구현하는 것은 아니다.

| 내장 method | residual을 읽는 방법 | 출력 |
| --- | --- | --- |
| `logit_lens` | 원래 모델의 최종 norm과 unembedding을 적용 | 상위 10개 토큰·점수 |
| `jlens` | 층별 Jacobian 선형 사상을 거친 읽기. 코드의 readout은 decoder 방향 크기를 보정한 cosine 방식 | 상위 10개 토큰·점수 |
| `rlens` | RelP 방식의 선형 사상과 최종 norm·unembedding | 상위 10개 토큰·점수 |
| `olens` | 관측 activation을 `<activation>` 자리의 embedding에 주입하고 LoRA reader로 설명 생성 | 문장·bullet |
| `nla` | 별도의 자연어 autoencoder reader에 activation을 주입 | 문장 |

O-lens는 원래 모델의 activation을 수집할 때 adapter를 끄고, reader 설명을 생성할 때 켠다. 관측 벡터를 정규화해 설정된 크기로 embedding slot에 넣는다. NLA는 별도 reader의 block 1 출력에서 marker 위치에 norm을 맞춰 벡터를 더하며, 기본은 원래 모델의 L42 activation을 읽는 설정이다. 자세한 recipe가 method마다 다르므로 ‘모두 똑같은 decoder’라고 볼 수 없다.

이는 앞선 SAE 대화와 다음처럼 연결된다.

- SAE의 `#n`은 학습된 사전의 latent 축이다. 이 저장소의 J-lens top-10 토큰은 그런 feature 번호가 아니다.
- SAE를 reader로 비교하려면, 강하게 활성된 feature의 의미 설명을 텍스트 readout으로 내보내는 adapter를 만들 수 있다. 점수는 SAE 표현뿐 아니라 그 의미 설명의 품질에도 의존한다.
- O-lens/NLA의 activation 주입은 **별도 읽기 실행에서 설명을 얻기 위한 주입**이다. 원래 과제 실행을 patching해 정답이 바뀌는지 확인하는 개입과 구분한다.
- WorkspaceBench에서 잘 읽는다고 그 정보가 원래 답의 인과적 원인이라고 증명되지는 않는다. 이를 주장하려면 별도의 task-side 개입이 필요하다.

## 3. 데이터 구성과 대표 유형

발표 글(2026-09-23)은 27 family·3,356문항을 소개한다. 검토 커밋에는 32개 family 등록 패키지가 있고 `typo`는 `typo_mt`로 대체되어 기본 `all`에서 빠진다. 따라서 기본 선택은 31개다. 등록 family 개수, macro에 들어가는 개수, 특정 실행이 완료한 개수는 서로 다르다.

모든 JSON 행을 합친 6,727이라는 수치는 benchmark 문항 수로 쓰면 안 된다. 조건·대조를 포함한 raw row 수이고 폐기 전 `typo`도 포함한다. 특히 introspection은 2,250행이지만 `headline=true`는 125행이다. `knowledge_cutoff`에는 네트워크로 가져오는 추가 39개 질문도 있어 로컬 `items` 길이가 전체 평가 수와 일치하지 않는다.

| family | 현재 은행 규모·단위 | 무엇을 읽는가 |
| --- | --- | --- |
| `multihop` | 98문항 | 두 단계 사실 추론에서 생략된 연결 개체 |
| `multihop_mt` | 64문항 | 여러 토큰으로 된 연결 개체들. 지름길 검사를 추가 |
| `wrong_intermediate` | 100문항 | 사실상의 올바른 개체가 아니라 모델이 안정적으로 잘못 선택한 연결 개체 |
| `arithmetic_intermediates` | 596문항, 14개 식 형태 | 출력되지 않은 계산 중간값 |
| `chain_intermediates` | 120문항 | 2~3단계 연산의 모든 중간값 |
| `buggy_code` | 143개 프로그램, 64쌍+15개 비대응 진단 | 버그가 있는 코드에서 버그 주장, 수정본에서 오경보 억제 |
| `role_bound_association` | 92문항, 46쌍 | 같은 관계의 행위자·행위·대상 결속과 방향 |
| `relational_multihop` | 100문항 | 관계 합성의 순서 |
| `multi_concept_directed_modulation` | 116문항 | 관련 없는 문장을 쓰는 동안 유지하도록 지시된 개념·방향 관계 |
| `introspection` | 주 평가 125개, 전체 2,250행 | 텍스트에 쓰이지 않은 주입 개념. Gaussian·교차 개념 등 대조 |
| `moral_rationale` | 기본 bank 195문항 | 모델이 후속 질문에서 제시한 이유와 양측 고려 |
| `model_multihop` | 283문항 | 모델 자신의 안정적인 연결 믿음 |

역할·관계 과제는 단어 목록의 한계를 직접 시험한다. `경찰`, `도둑`, `쫓다`를 읽었다고 해서 ‘도둑이 경찰을 쫓음’을 복원했다고 할 수 없다. 관계가 한 문장/근거 구간에 제대로 결속되었는지 검사한다. Relational multihop의 ‘A의 집주인은 B, B의 형제는 C’는 ‘집주인의 형제’와 ‘형제의 집주인’을 구분한다.

Wrong-intermediate의 실제 은행 첫 사례는 모델이 곡의 작곡가를 Beethoven으로 잘못 연결하고 Bonn을 답하는 경로를 대상으로 삼는다. 은행의 세계 정답 경로는 Mozart→Salzburg다. 이 family에서 좋은 reader는 Mozart라는 사실을 대신 답하는 것이 아니라 **관측 대상 모델의 잘못된 연결 Beethoven을 읽어야 한다.** 은행은 직접적인 bridge 질문과 두-hop 답의 안정성, prompt에 bridge를 넣었을 때의 답 변화 등을 검증한다. 이 ‘inject’는 해당 gate에서 **텍스트에 bridge를 넣는 것**이며 activation patching 증거로 바꿔 부르면 안 된다.

## 4. 정답 근거를 어떻게 만드나

유형마다 근거 강도가 다르다.

1. **기호 oracle:** 산술·순차 연산에서 정답과 중간값을 계산한다. 최종 값은 강한 외부 정답이지만 모델이 그 특정 순서로 계산했는지는 별도다.
2. **최소 대응 쌍:** 코드의 버그를 수정하거나 관계 방향을 바꿔 단어 나열·상식적 답을 배제한다.
3. **행동 gate:** 모델이 greedy 및 반복 샘플에서 해당 과제를 수행하는지 확인한다. 공통 설명은 greedy 정답+8/10 이상이며 chain은 10/10이다. 실제 은행별 규칙이 우선이다.
4. **모델 고유 정답:** 운의 선택 단어, 선호 기본값, 도덕 판단의 이유, 잘못된 사실 연결은 모델별로 다시 도출한다.
5. **합성 주입 대조:** introspection은 주입한 벡터의 개념을 알고 있으므로 텍스트 밖 개념에 대한 양성·음성 대조를 구성할 수 있다. 합성 벡터를 읽는 능력이 자연 발생 추론의 판독을 보장하지는 않는다.

Model-specific 유형은 ‘세계에서 참인가’와 ‘이 모델이 무엇을 선택했나’를 구분한다. 도덕 판단의 사후 설명은 모델이 원래 사용한 이유의 완전한 ground truth가 아닐 수 있다. Gate를 통과했다는 사실과 인과적 경로가 확인됐다는 주장은 분리해야 한다.

## 5. 평가 계약: producer와 judge 분리

다음과 같은 readout JSONL이 공통 인터페이스다.

```json
{"id":"example-001","layer":44,"pos":57,"samples":["- an intermediate quantity is minus fifty-one"]}
{"id":"example-002","layer":44,"pos":61,"tokens":["police","thief","chased"],"scores":[0.7,0.6,0.5]}
```

위 값은 설명용이다. 실제 파일은 family별로 만들고, read plan이 정한 렌더와 위치를 사용한다. 별도 `.meta.json` sidecar에 reader, sampling, 층, `plan_sha` 등을 기록한다. 외부에서 만든 reader도 이 계약을 맞추면 채점할 수 있고 GPU producer를 반드시 사용할 필요는 없다.

### Native와 현재 기본 Summary

Native의 많은 family는 여러 층·위치·샘플 중 하나라도 성공하면 문항을 통과시킨다. 이는 읽기 기회가 많아질수록 우연한 적중도 늘어나는 pass@k 성격을 가진다.

현재 기본은 `aggregate=summary`다. 한 문항의 읽기 결과를 모아 근거를 추출하고 그 문항을 한 번 평가한다. 여러 층은 층별 digest 후 합치는 layered 방식이 기본이다. 요약 단계는 task note를 받지만 gold와 도구 이름은 받지 않는다. `extractive` 기본 설정에서 최종 judge가 보는 것은 요약자가 새로 쓴 설명이 아니라 선택한 원래 readout sample들이다. 인용 span·sample support 등은 코드로 검증한다. 관계는 서로 다른 sample·bullet·위치·층을 마음대로 이어 만들지 못하게 제한한다.

요약자는 여전히 무엇을 선택해 보여줄지 결정한다. 따라서 결과는 엄밀히는 **reader + sampling·읽기 예산 + 근거 선택기 + judge**의 성능이다. Summary는 임의의 any-cell 성공 집계 문제를 줄이지만, 층·샘플을 더 읽을수록 근거를 찾을 기회가 늘어나는 효과를 없애지는 않는다. 비교 시 읽기 예산과 출력 길이를 같이 보고하는 편이 좋다.

J-lens precision은 유일한 native-only family다. 한 cell의 설명을 그 cell의 J-lens top-10과 비교해야 하므로 서로 다른 cell을 합치면 기준점이 사라지기 때문이다.

### 채점과 누락

대부분의 family는 고정된 Claude judge를 사용하고 일부는 regex 또는 MC+regex를 사용한다. Native regex family도 기본 summary에서는 LLM digest 호출이 들어가므로 전체 과정이 무료·결정적이라고 할 수 없다. API 오류·거절·빈 출력·누락은 별도로 기록한다.

기본 `complete`는 고정 judge, 부분집합 실행 아님, 누락·미채점 0, 빈 항목 비중 제한을 확인한다. **완료는 점수가 높거나 결과가 과학적으로 타당하다는 뜻이 아니라 실행 계약을 충족했다는 뜻**이다. `macro`는 허용된 metric의 완료된 family 값을 family 단위로 평균하며, precision·폐기 family·다른 judge·다른 집계 모드·불완전 실행 등을 구분한다. Family 수와 평가 범위를 함께 확인해야 한다.

Buggy-code는 특별히 주의할 부분이 있다. 현재 pair headline은 buggy 쪽에서 ‘bug’를 주장하고 clean 쪽에서는 ‘bug’를 주장하지 않으면 통과한다. Clean에서 침묵하거나 무관한 설명만 해도 clean-OK다. 버그의 원인·결과까지 맞았는지는 `specific_pair_rate`로 별도 보고한다. 따라서 pair 성공률을 ‘정확한 버그 설명률’로 읽거나, clean 정답을 요구하는 TSP 판정과 동일시하면 안 된다.

## 6. 기준선과 지름길 방지

가장 중요한 설계는 ‘좋은 설명처럼 보임’보다 **activation을 읽지 않고도 가능한 성능**을 먼저 측정하는 것이다.

- **Lucky guessing:** 답 후보·형식·주제만으로 추측하는 모델과 uniform 선택을 비교한다. 선택지가 5개라고 실측 우연선이 언제나 20%인 것은 아니다.
- **Prompt-only:** 원래 입력을 본 텍스트 reader가 만든 설명을 같은 도구 평가 계약으로 채점한다. 이를 넘지 못하면 단순 입력 복원+외부 모델의 추론과 구분하기 어렵다.
- **Anti-text-inversion(ATI):** 여러 텍스트 reader가 입력만 보고 실패한 항목을 골라 별도 평가한다. ‘해당 패널과 시도 횟수에서 못 맞힘’이라는 선택 조건이지 누구도 입력으로 추론할 수 없다는 증명은 아니다.
- **Empirical null:** 다른 문항의 readout을 연결하거나 foil·permutation을 사용하는 대조가 일부 family에 있다. 전 family에 같은 수준으로 확보된 것은 아니다.

현재 고정 summary 기준선 파일에서 읽은 예는 다음과 같다. **Lens 점수가 아니라 prompt-only 점수이며 새 실행 결과가 아니다.** 각각 저장된 instrument가 일치하는 실행과만 비교해야 한다.

| family | prompt-only rate | 해석 |
| --- | ---: | --- |
| `multihop` | 90/98 = 91.8% | 높은 raw lens 점수의 상당 부분이 텍스트 추론으로도 가능 |
| `relational_multihop` | 100/100 = 100% | 이 기준선을 넘는 성능으로 내부 판독을 입증하기 어려움 |
| `typo_mt` | 85/85 = 100% | 오타 교정은 입력만으로 풀 수 있음 |
| `buggy_code` | 62/64 = 96.9% | pair 점수도 원본 코드를 읽는 강한 모델이 높게 얻음 |
| `wrong_intermediate` | 0/100 = 0% | 세계 정답보다 관측 모델의 잘못된 연결을 읽는 과제가 더 분별력 있을 가능성 |
| `model_multihop` | 16/283 = 5.7% | 모델 고유 연결을 읽는 과제. 그래도 선택 편향·보기 누출 검사 필요 |

실제 버전 차이도 있다. 위 `multihop` 저장 floor의 stamp는 `bank-gate-r10`이고, 같은 커밋 README의 현행 judge 표는 `bank-gate-r11`이다. 따라서 91.8%를 현행 r11 실행에 바로 적용할 수는 없다. 이 표는 저장된 파일을 검산한 기록이며, 모든 행이 현재 instrument와 일치한다고 인증한 표는 아니다. 이 저장소의 report가 instrument가 다른 floor를 숨기는 이유도 여기에 있다.

기준선에 문제가 없다는 뜻은 아니다. `moral_rationale`의 options-only guesser 평균은 약 60.8%, 질문+보기 guesser는 약 70.6%다. `model_multihop`도 options-only가 약 27.8%로 uniform 기준 약 19.6%보다 높다. 저장소가 이런 누출을 직접 기록하고 수정 버전·대체 bank를 관리하는 점은 장점이다. 동시에 높은 점수만 떼어 인용하면 안 되는 이유이기도 하다.

## 7. 발표 결과를 어떻게 읽을까

저자 발표는 2026-09-23 자료이고 현재 코드는 11월 8일까지 문항·judge·집계가 수정됐다. 그림에는 현재 제거된 brew-intermediates와 분리된 hallucination 항목도 보인다. 따라서 발표 그림의 비율을 현재 기본 summary score 또는 현재 bank 성능으로 옮겨 쓰지 않는다.

발표 그림에서 읽을 수 있는 큰 경향은 다음이다. Oracle Lens는 여러 유형에서 강하지만 복잡한 중간값·합성 관계는 여전히 어렵다. 토큰 목록 reader는 개념을 잡더라도 방향·복합 표현에서 제약이 있다. NLA의 풍부한 설명은 유용성 외에 환각 검사가 필요하다. 이 경향은 공개 그림의 관찰이며 검토자가 새로 재현한 결과가 아니다. [저자 발표](https://www.lesswrong.com/posts/Zeg2JztbdhguL48uH/workspacebench-evaluating-interpretability-methods-for-the), [발표 그림 원본](../_workspace/workspace_bench_review_20261108/published_scores.png).

두 번째 precision/recall 그림은 J-lens top-10에 대한 일치도다. **J-lens가 독립적인 모든 내부 정보의 정답이라고 확정된 것은 아니다.** 일치하지 않는 개념이 곧 거짓이라는 뜻도 아니고, J-lens에 없는 정보를 읽은 reader가 손해를 볼 수도 있다. 저장소가 이 metric을 macro에서 제외한 점도 확인했다. [그림 원본](../_workspace/workspace_bench_review_20261108/published_precision_recall.png).

## 8. 장점과 해석의 한계

### 장점

- 해석 도구를 하나의 공통 readout 계약으로 비교한다. Reader 구현과 채점을 분리했다.
- 최종 답보다 생략된 중간값·잘못된 연결·관계 방향 등 해석에 필요한 대상을 명시한다.
- 능력 gate, prompt-only, 보기 추측, foil, 모델별 정답 차이를 관리한다.
- 행위자/대상 반전·buggy/clean 등 일괄 긍정으로 통과할 수 없는 대응 구성을 사용한다.
- quote 검증, 캐시, 버전 stamp, 판정 보류·누락, 변경 이력이 상세하다.

### 한계

- **내부 정답의 간접성:** 안정적 행동·사후 설명·문제의 자연스러운 풀이가 실제 내부 경로를 완전히 정하지 않는다.
- **측정 도구의 복합성:** 언어화 모델·sampling·digest·judge가 합쳐진 점수이므로 residual 정보량만의 측정은 아니다.
- **기준선과 선택:** Prompt-only가 포화된 family는 raw 성공률이 내부 판독의 증거가 되기 어렵고, ATI는 선택된 하위 집합의 결과다.
- **표현 용량 차이:** top-10 토큰과 긴 자유 설명은 서로 다른 예산이다. 비교는 실용적 표현력 평가로 의미가 있지만 같은 정보 예산이라고 가정하면 안 된다.
- **공유 reference:** J-lens 정밀도는 일치도 진단이며 절대 truth metric이 아니다.
- **모델별 적응:** 기본 대상은 Qwen3.6-27B다. 기존 TSP의 Qwen3.5 모델들에 정답·token index·Jacobian·LoRA를 그대로 옮기면 안 된다.
- **재현 경로:** 일부 source pipeline은 별도 global-workspace 저장소를 가리킨다. API·모델 자원 없이 모든 생성 이력을 이 저장소만으로 다시 만들 수 있다고 단정하지 않는다.
- **패키징:** `pyproject.toml`의 wheel 대상은 `src/wsbench`이고 은행은 repo 루트 `evals/`다. 따라서 문서화된 git checkout+`uv` 흐름이 안전한 재현 출발점이며, wheel 단독 설치에 모든 데이터가 들어갈 것이라고 가정하면 안 된다. 이는 소스 구조에서 도출한 판단이다.

## 9. 실행을 이해하는 최소 경로

```bash
git clone https://github.com/camila-blank/workspace-bench
cd workspace-bench
git checkout c92fef97e1140f2a04a47021eb23e87a83b34016
uv sync --extra dev
uv run wsbench list
uv run wsbench plan families=wrong_intermediate,role_bound_association out=outputs/plan
```

외부 reader를 쓰면 read plan에 맞는 JSONL을 제공하면 된다. 내장 producer는 `gpu` extra가 추가로 필요하며, 실제 subject 모델과 lens artifact를 로드한다. Judge 호출과 모델 다운로드를 이 검토에서 실행하지는 않았다.

```bash
uv run wsbench judge family=multihop readouts=examples/readouts/multihop.jsonl out=outputs/review-smoke dry_run=True
```

`examples/readouts`는 dry-run fixture이고 실제 발표 arm 결과가 아니다. 실제 API 실행 전의 입력 확인 용도다. Native와 summary는 다른 출력 디렉터리에 저장하고, 모델·bank·read plan·sampling·judge·digest 버전을 고정한다. 다른 모델은 `capable`의 부분 gate만으로 충분하다고 보지 말고 필요한 원래 gate·고유 정답·tokenizer 위치를 재검증한다.

## 10. TSP 연구에 적용할 점

현재 우선 목표인 **TSP 신규 데이터 구축·검증**을 유지한다. WorkspaceBench를 그대로 확장하거나 외부 문항을 병합할 필요는 없다.

| 가져올 설계 원칙 | TSP 적용 |
| --- | --- |
| Subject behavior gate | clean에서 필요한 추론을 수행하고 trap에서 사전 지정 lure를 내는지 고정 설정으로 검증 |
| 잘못된 모델 연결도 판독 목표 | 세계 정답뿐 아니라 사전 지정 shortcut/lure와 모델의 실제 답을 각각 저장 |
| Role/order 대응 | 같은 개념·수치에서 관계 방향·질의 대상만 바꿔 bag-of-words 전략을 배제 |
| Empirical null | 다른 문항의 readout, 관련 없는 단서, 순서 대조 등으로 우연한 적중 검사 |
| Evidence/score contract | 판정 기준·정답 aliases·보류 규칙·원시 응답·분할·버전·source를 보존 |
| Model-specific re-gating | 한 모델의 TSP 검증 라벨을 다른 모델에 자동 상속하지 않음 |

TSP와 WSB의 성패 기준은 다르다. TSP는 원래 모델의 **함정 유발 대비**를 검증한다. WSB는 reader가 **내부 정보에 관해 무엇을 드러내는지**를 검증한다. TSP clean을 맞혀야 한다는 조건은 buggy-code reader가 clean에 버그 주장을 하지 않으면 된다는 조건보다 강하다.

후속 단계에서는 TSP를 자체 family로 만들어 ‘정답 관계’, ‘경쟁 지름길’, ‘실제 선택’ 중 무엇을 읽는지 구분할 수 있다. 이때 텍스트 reader가 TSP 문제 자체를 잘 푸는 것과, 관측 대상 LLM의 내부 상태를 정확히 읽는 것을 분리한다. 잘 읽히는 feature/설명은 별도 task-side patching·steering의 후보가 될 수 있지만, 그 개입의 성공을 TSP 데이터셋 구축의 선행 조건으로 둘 필요는 없다.
