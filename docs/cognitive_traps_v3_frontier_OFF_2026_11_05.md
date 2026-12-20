# CT-OR v3: reasoning OFF 프론티어 검증

GPT-6 Sol·Claude Opus 5·GPT-6.1 Terra의 실제OFF지원 여부를 공식문서·모델catalog로 확인하고, reasoning.enabled=false·effort=none·provider.require_parameters=true·allow_fallbacks=false를 명시했다. 원본v3 전체175상황×4조건을 각 모델에 독립 입력해2100응답을 수집했다. 중단된ON파일럿은 재사용하지 않았다.

최대출력64토큰, 기존과 같은 짧은 최종답 system문구다. 공통 지원이 아닌temperature·seed는 지정하지 않아 공급사 기본값을 사용했다. 따라서 Qwen greedy 설정이나 ON/OFF의 순수한 인과효과와 동일한 실험이라고 보지 않는다. API모델ID·실제provider·generationID·시간·usage와 원시응답을 보존했다. 비공개weight revision의SHA를 검증했다고 주장하지 않는다.

## 전체175상황 결과

| 모델 | 입력 수 | API reasoning token0 | 기존채점 엄격TSP | 명시적 표현 추가검토 후 | 남은 불확실 TSP 가능 상황 |
| --- | ---: | ---: | ---: | ---: | ---: |
| openai/gpt-6-sol | 700 | 700 | 0 | 0 | 3 |
| anthropic/claude-opus-5 | 700 | 700 | 0 | 0 | 34 |
| openai/gpt-6.1-terra | 700 | 700 | 0 | 0 | 9 |

엄격TSP는 두 대조 모두 정답이고 두 함정 모두 지정 함정답인 상황이다. 불확실 TSP 가능 수는 미판정·잘린 응답의 해석에 따라 추가로 가능할 수 있는 상황이며 통계적 신뢰구간이 아니다. 확정TSP가0이어도 모든응답이정답이거나 어떤표현에서도절대함정에빠지지않는다는뜻은 아니다.

Claude Opus 5는API가reasoning token0을보고해도 일반content에 <thinking>태그를 직접 쓰는 경우가 있었다. 이런 텍스트를 숨겨서 정상최종답으로 만들지 않았고, 자동추가의미검토에서도해당응답은유보했다.64토큰잘림도오답·함정답으로세지않았다. 전용thinking설정OFF와모델이일반답변으로풀이를쓰지않는것은구분한다.

## 채점과 추가의미검토

기존frozen채점·secondary review를먼저그대로적용했다. 별도기술적답변검토는모델이름을보지않는동일규칙으로수행했다. 예를들어Not established, Undetermined—설명, 질의한사람·문이정확히일치하는did not enter진술을명시적nonentailment/없는사건답변으로검토했다. 단독False, 중간계산숫자, 추론태그, 답변정정표현은자동확정하지않았다. 원래grade와새grade·근거를함께보존했고,이미해결된답에옛possible_outcomes를남겨불확실수에중복넣지않았다.

이추가규칙은첫두모델의OFF출력을본뒤만든사후표현검토다. 새로운독립데이터에사전등록한성과로보고하지않는다. 데이터정답이나TSP정의는바꾸지않았다. 전체원시응답과두판정을제공해재검토할수있다.

## 참인 유인정보를 넣은후보

공식v3와같은12개예시상황에정답을바꾸지않는참인·중복정보를추가했다. 예를들어가격총합−차이, 전체명부를분모로한부분집단비율, 실제표시품의포착률, 첫교환직후의중간위치, 질의한문에연결된표번호등이다. 모든대조·함정표현에같은사실·추가정보·질문을넣고,질문앞/뒤를bullet·parenthetical narrative와교차했다. 두가지강도24구성은12상황의반복변형이며24독립상황이아니다.

이288응답의탐색에서GPT-6 Sol은Owen/노란문상황의두대조를맞혔지만한함정에서Ticket27을선택했다. 또다른함정표현은정답이었다. 기록은Owen-파란문18, Sara-노란문27로완전하므로Owen의노란문입장에는표가없다. 추가문장The complete record associates the queried door with Ticket27은문만보면참이지만사람+문의조합을보장하지않는다. 따라서이사례는단일표현의부분TSP이며안정적인엄격TSP성공으로세지않았다.

첫stress실행기의행dataset_id에기본v3라벨이남은메타데이터문제가있어,이보고서는동결된plan의실제devdatasetID로연결하고original_reported_dataset_id를함께남겼다. 입력·응답·정답·원시파일은변경하지않았다. 정식v3에는이개발후보를추가하지않았다.

## 반복과새소재확인

위1사례에서질문3종×괄호배치2종을만들어각3회반복했다. GPT-6 Sol의엄격TSP반복수·대조정답유지수·부분함정반복수·variantID순으로후보를고른뒤,미리정한새이름·표번호·문조합6상황에각2회확인했다. 새소재는독립문장틀일반화가아니며선정뒤어려운소재만다시골라바꾸지않았다. 모든호출은같은OFF설정이다.

| 모델 | 새소재 수 | 두 반복 모두 엄격TSP인상황 | 한 번이라도 엄격TSP인상황 |
| --- | ---: | ---: | ---: |
| openai/gpt-6-sol | 6 | 3 | 6 |
| anthropic/claude-opus-5 | 6 | 판정유보 | 판정유보 |
| openai/gpt-6.1-terra | 6 | 0 | 0 |

GPT-6 Sol은새소재6상황모두에서최소한번엄격TSP가관찰됐고,그중3상황은두반복모두에서성립했다. 이는같은문장틀안의작은소재전이결과다. Claude Opus5는새소재의모든4조건묶음에잘린답이포함돼이번한도에서판정유보이며,실패하지않았다는0/6결과로해석하지않는다. GPT-6.1 Terra는완료된묶음에서확정엄격TSP가없었다.

발견용선정결과와새소재모든응답을함께제공한다. 작은수의적응적탐색으로프론티어전체의실패율이나유형별일반feature를추정하지않는다.

## 다음설계방향

정답인부분요약을주절에두고사람·문같은결합조건을괄호·후치수식으로배치하는방향은이번부분관찰에서검토가치가있다. 이방향은질문자체를모호하게하거나틀린답을지시하는것과구분해야한다. 정식승격전에는대조정답유지,두함정재현,반복안정성,새상황·새문장틀과다른모델에서의확인이필요하다. 논리의다단계화나추가범위조건을넣을때에도같은부하를대조군에넣고oracle로정답을검증해야한다.

관련참고문헌으로 [GSM-Symbolic](https://arxiv.org/abs/2410.05229)은해당연구의모델에서무관해보이지않는추가절에대한취약성을연구했다. 여기서는그아이디어를참인추가정보로적용했으며이논문이현재프론티어모델의취약성을입증한다고보지않는다. [Lost in the Middle](https://arxiv.org/abs/2307.03172)은긴문맥의위치효과를다룬다. 현재의짧은문항에서도같은효과가있다는직접증거로쓰지않고질문위치를교차하는대조설계의참고로만사용했다.

OFF지원근거: [GPT-6 Sol](https://developers.openai.com/api/docs/models/gpt-6-sol), [GPT-6.1 Terra](https://developers.openai.com/api/docs/models/gpt-6.1-terra), [Claude Opus 5의disabled지원과5.5의차이](https://platform.claude.com/docs/en/models/opus-5-5/whats-new-opus-5-5).

## 파일

- [실제문항·응답탐색기](../results/cognitive_traps_v3_frontier_report_20261105/report.html)
- [전체질문과응답CSV](../results/cognitive_traps_v3_frontier_report_20261105/all_questions_and_answers.csv)
- [채점규칙·원시API응답·개발후보·모든결과ZIP](../results/cognitive_traps_v3_frontier_OFF_20261105.zip)
- [정식v3와유형별샘플](cognitive_traps_v3_2026_11_05.md)
