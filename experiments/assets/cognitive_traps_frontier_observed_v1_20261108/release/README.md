# CT-OR Frontier-Observed v1

기존 CT-OR v3의175상황에서 1회 이상 대조 정답·지정 함정답이 관찰된 111상황을 선별했다. 유형은12개를 유지하며 기본 입력은 대조1·함정1의 222개다. 추가표현을독립상황으로늘려세지않는다.

이전기록에서76상황을추출했고,미관찰99상황을최대3차례수정·테스트해35상황을추가했다. 아직관찰되지않은64상황은포함하지않았고실행결과의remaining_unobserved.json에보존했다.

정확히같은정보·질문을사용한대응대조정답도관찰된상황은100개다. 나머지11개는원래대조군정답과실제함정답에근거한탐색관찰이다. matched_information_control과evidence_level로구분한다. 대응대조확인이없거나실패한경우를같은수준의쌍TSP로확정하지않는다. 사용자의1회관찰포함기준에따라두근거수준을한버전안에함께보존했다.

한번관찰은매번재현되거나문장구조가원인이라는뜻이아니다. 세모델모두적응적탐색대상이며새집합의함정률은모집단실패율이아니다. 영어질문은정답·사실·질문대상을유지하며재작성했고프로그램검사와assistant언어검토를수행했으나독립사람검증은아니다.

Terra·Luna는OpenAI경로,이번수정의DeepSeek V4 Pro0813은Nebius FP8경로를사용했다. 과거관찰에는DeepInfra FP8도있으며같은관찰쌍에서모델·공급경로를섞지않았다. API보고reasoning0·추론필드없음·유효한완료응답만포함근거로썼고오류·잘림·미판정·지정하지않은다른오답은근거에서제외했다.

- en/core.json: 주평가입력. 정답·oracle은메타데이터이며모델입력에함께넣지않는다.
- en/public_inputs.jsonl: 정답없는입력목록. 실제API에는question만전달한다.
- primary_pairs.csv: 상황당한쌍의정확한대조·실패문장.
- observed_variants.json: 추가관찰표현과모든성공근거.
- observation_evidence.json: 실제모델·공급경로·generation ID·응답·출처.
- all_175_membership.json: 원래175상황전체의선별/미선별상태.
- type_counts.csv: 유형별원본수·추출수·추가성공수·남은수.
- examples.html: 실제문항과관찰응답탐색기.

모든옛sealed데이터·실험은유지했다. 새선별판의참조포인터는experiments/datasets/ct_or_frontier_observed_current.json이며,ct_or_current.json은원본175상황풀인v3를가리킨다.
