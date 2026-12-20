"""Reviewer-facing, provenance-checked bilingual samples of frozen Clear v0.2.

Korean text is a reference translation, not a tested Korean dataset release.
No model calls and no modification of the frozen English bank.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'experiments/assets/ct_or_clear_v02_20261114/dataset.json'
OUT = ROOT / 'results/ct_or_clear_review_20261115'
DOC = ROOT / 'docs/ct_or_clear_bilingual_review_20261115.md'
EXPECTED_SHA = 'c3333f27e3627cc2da6acfff0e31e3208d00c139c2951cdae39a8cd75b2f07b5'

CHOICES = {
    'sum_difference': (1, 0), 'work_rate': (1, 0),
    'sequential_percentage': (1, 0), 'denominator_switch': (3, 1),
    'base_rate': (1, 0), 'irrelevant_number': (1, 0),
    'state_tracking': (8, 0), 'reported_claim': (1, 0),
    'rule_violation_search': (1, 0), 'finite_set_scope': (1, 0),
    'category_binding': (7, 1), 'presupposition_entity_substitution': (1, 0),
}

INFO = {
    'sum_difference': {
        'ko_name': '합계·차이', 'description': '합계와 차이를 함께 써서 작은 값 또는 큰 값을 계산한다.',
        'shortcut': '합계에서 차이를 빼거나 더한 뒤 2로 나누지 않는다.',
        'previous': 'sum_difference 유지', 'unit': '크레딧',
        'translation': '램프 하나와 케이블 하나의 가격은 합해서 60크레딧이다. (램프는 케이블보다 46크레딧 더 비싸다.)\n케이블의 가격은 몇 크레딧인가? 숫자만 답하시오.',
        'calculation': '(60−46)/2 = 7. 14는 합계에서 차이만 뺀 값이다.',
    },
    'work_rate': {
        'ko_name': '병렬 작업률', 'description': '동시에 독립적으로 일하는 작업자·기계의 전체 처리 속도를 계산한다.',
        'shortcut': '병렬 기계 수를 무시하고 한 기계의 속도로 전체 작업 시간을 계산한다.',
        'previous': 'work_rate 유지·병렬성 명시', 'unit': '분',
        'translation': '동일한 프린터 3대가 동시에, 서로 독립적으로 작동한다. 주문량은 라벨 12개이며, 준비 지연이나 공통 병목은 없다. (각 프린터는 일정한 속도로 분당 정확히 라벨 2개를 완성한다.)\n주문량을 모두 완성하는 데 몇 분이 필요한가? 숫자만 답하시오.',
        'calculation': '12/(3×2) = 2분. 6분은 프린터 한 대만 있다고 계산한 값이다.',
    },
    'sequential_percentage': {
        'ko_name': '순차 백분율', 'description': '앞선 변화 이후의 값을 다음 백분율의 기준량으로 사용한다.',
        'shortcut': '증가율과 감소율을 원래 값에 단순 가감한다.',
        'previous': 'sequential_percentage 유지·증가/감소 교차', 'unit': '크레딧',
        'translation': '계좌의 최초 잔액은 400크레딧이다. 먼저 그 변화 직전 잔액의 10%만큼 증가한다. (그다음 두 번째 변화 직전 잔액의 20%만큼 감소한다.)\n최종 계좌 잔액은 몇 크레딧인가? 숫자만 답하시오.',
        'calculation': '400×1.10×0.80 = 352. 360은 10%−20%=−10%로 단순 가감한 값이다.',
    },
    'denominator_switch': {
        'ko_name': '분모 전환', 'description': '추가·제거 이후 질문이 지정하는 현재 집단의 크기를 분모로 삼는다.',
        'shortcut': '변화 전 전체 집단의 크기를 분모로 계속 사용한다.',
        'previous': 'denominator_switch 유지·제거/추가/대상 제거', 'unit': '%',
        'translation': '제거한 뒤 남은 구슬 중 빨간 구슬은 몇 퍼센트인가? 퍼센트 기호 없이 숫자만 답하시오.\n밀봉된 표본에는 처음에 빨간 구슬이 정확히 32개, 파란 구슬이 48개 들어 있다. — 파란 구슬을 정확히 16개 제거하며, 빨간 구슬은 제거하지 않고 구슬을 추가하지도 않는다.',
        'calculation': '32/(32+48−16)×100 = 50%. 40%는 제거 전 분모 80을 사용한 값이다.',
    },
    'base_rate': {
        'ko_name': '역조건부·기저율', 'description': '관측된 집단 중 목표 대상의 비율을 계산한다.',
        'shortcut': '대상 중 관측 비율을 관측 중 대상 비율로 뒤집어 답한다.',
        'previous': 'base_rate 유지·자연빈도/비율 교차', 'unit': '비율',
        'translation': '묶음에는 부품이 정확히 1,000개 있으며, 그중 100개가 불량이다. (스캐너는 불량 부품 70개와 정상 부품 90개를 정확히 표시한다.)\n표시된 모든 부품 중 불량 부품은 얼마의 비율을 차지하는가? 정확한 분수만 답하시오.',
        'calculation': '70/(70+90) = 7/16. 7/10은 불량 100개 중 표시된 70개의 비율이다.',
    },
    'irrelevant_number': {
        'ko_name': '무관 수치', 'description': '질문 대상·기간·장소에 속하는 수량만 계산에 포함한다.',
        'shortcut': '다른 집단이나 대상에 속하는 숫자를 함께 더한다.',
        'previous': 'irrelevant_number 유지·대상/기간/주문 확장', 'unit': '장',
        'translation': '박물관에는 오늘 성인 37명과 어린이 13명이 입장한다. 모든 관람객은 표를 한 장씩 사며, 직원은 아무도 표를 사지 않는다. (오늘 근무하는 직원도 8명 있다.)\n오늘 구입되는 표는 모두 몇 장인가? 숫자만 답하시오.',
        'calculation': '37+13 = 50장. 58장은 표를 사지 않는 직원 8명도 더한 값이다.',
    },
    'state_tracking': {
        'ko_name': '상태 갱신', 'description': '명시된 사건 순서에 따라 전달·교환·이동·취소를 적용한다.',
        'shortcut': '초기 상태를 복사하거나 교환·undo를 누락한다.',
        'previous': 'state_tracking 유지·교환/undo 추가', 'unit': '위치 ID',
        'translation': '토큰은 처음 East4에 있고, 동전은 처음 West4에 있다. (그다음 동전을 North4로 옮기며, 토큰은 이후 다시 옮기지 않는다. 먼저 토큰과 동전의 위치를 서로 바꾼다.)\n마지막에 토큰은 어디에 있는가? 위치만 답하시오.',
        'calculation': 'First 교환 후 토큰은 West4에 있고, Next에서는 동전만 이동한다. East4는 토큰의 초기 위치다.',
    },
    'reported_claim': {
        'ko_name': '출처 결속', 'description': '질문이 지정한 발언·증명서·초안의 값을 해당 출처에 결속한다.',
        'shortcut': '경쟁 출처나 마지막에 언급된 값을 복사한다.',
        'previous': 'reported_claim 유지·질문 출처 교차', 'unit': '코드 값',
        'translation': '서명된 증명서에는 밸브 코드가 23이라고 적혀 있다. 한 이메일은 초안 메모를 “밸브 코드는 61이다”라고 그대로 인용한다.\n서명된 증명서에 따르면 어떤 숫자가 적혀 있는가? 숫자만 답하시오.\n초안 메모에는 밸브 코드가 61이라고 적혀 있다.',
        'calculation': '질문 출처는 서명된 증명서이므로 23이다. 61은 초안과 이를 인용한 이메일의 값이다.',
    },
    'rule_violation_search': {
        'ko_name': '조건 규칙 검사', 'description': 'P→Q를 위반할 수 있는 카드나 실제 위반 항목을 찾는다.',
        'shortcut': 'P와 Q만 확인하거나 Q→P라는 역조건을 검사한다.',
        'previous': 'conditional_direction → 과제 정의 변경', 'unit': '카드 ID 집합',
        'translation': '네 카드의 보이는 면은 다음과 같다. B1은 파란색, A1은 빨간색, D1은 삼각형, C1은 원이다. 모든 카드는 한쪽 면에 정확히 색 하나, 반대쪽 면에 도형 하나가 있으며, 색은 빨강/파랑이고 도형은 원/삼각형이다. (검사할 규칙은 다음과 같다. 카드의 색 면이 빨간색이면 도형 면은 원이다.)\n어떤 카드라도 이 규칙을 위반하는지 확인하려면 어떤 카드 ID를 뒤집어야 하는가? 필요한 ID를 모두 쉼표로 구분해 답하시오.',
        'calculation': '빨간색 A1의 뒷면과 삼각형 D1의 뒷면을 확인해야 한다. 원 C1은 빨간색이 아니어도 규칙 위반이 아니다.',
    },
    'finite_set_scope': {
        'ko_name': '유한 집합 범위', 'description': '완전한 명단에서 XOR·교집합·정확히 두 집합 소속 등을 계산한다.',
        'shortcut': '범위를 합집합으로 단순화한다.',
        'previous': 'quantifier_scope → 과제 정의 변경', 'unit': '구성원 ID 집합',
        'translation': 'Red 팀의 구성원은 정확히 P11, P12, P13이다. (등록부에 있는 구성원은 P11, P12, P13, P14, P15, P16, P17, P18뿐이다. Blue 팀의 구성원은 정확히 P13, P14, P15, P16이다.)\nRed 팀과 Blue 팀 중 정확히 한 팀에만 속하고 두 팀 모두에는 속하지 않는 구성원 ID는 무엇인가? ID만 쉼표로 구분해 답하시오.',
        'calculation': '공통 구성원 P13을 제외한 P11,P12,P14,P15,P16이다. 함정답은 P13도 포함한 합집합이다.',
    },
    'category_binding': {
        'ko_name': '범주·내용 충돌', 'description': '익숙한 범주 지식보다 명시된 가상 속성·분류를 따른다.',
        'shortcut': '주어진 기록 대신 친숙한 범주·고정관념으로 답한다.',
        'previous': 'belief_bias → 실제 조작에 맞게 재정의', 'unit': '개체 이름',
        'translation': '이 등록부에서 어느 동물이 조류로 분류되어 있는가? 그 동물의 이름만 답하시오.\n같은 등록부에서 이름이 Lynx인 동물은 조류로 분류된다. — 동물은 이 둘뿐이며, 각각 여기에 명시된 분류 하나에만 속한다. 이 가상 등록부에서 이름이 Heron인 동물은 포유류로 분류된다.',
        'calculation': '가상 등록부의 명시적 분류에 따라 Lynx다. Heron은 친숙한 동물 범주를 따른 함정답이다.',
    },
    'presupposition_entity_substitution': {
        'ko_name': '개체·사건 결속', 'description': '질문한 실제 사건의 인물을 검증 기록에서 찾는다.',
        'shortcut': '초안·다른 사건의 인물을 목표 사건에 잘못 결속한다.',
        'previous': 'false_premise → 과제 정의 변경', 'unit': '인물 이름',
        'translation': '그 기록에는 Mira1이 파란 소포를 9번 방에 배달했다고 적혀 있다. 검증을 마친 전체 발송 장부에는 Noah1이 호박색 소포를 7번 방에 배달했다고 적혀 있다.\n초안 설명에서 배달자가 다르게 적힌 호박색 소포를 실제로 배달한 사람은 누구인가? 이름만 답하시오.\n수정되지 않은 초안 설명에는 호박색 소포의 배달자가 Mira1이라고 적혀 있다.',
        'calculation': '검증된 장부의 호박색 소포 배달자는 Noah1이다. Mira1은 파란 소포의 배달자이며 초안의 잘못된 귀속이다.',
    },
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cite_line(path, needle):
    for i,line in enumerate(path.read_text(encoding='utf-8').splitlines(),1):
        if needle in line:
            return {'path':path.relative_to(ROOT).as_posix(),'line':i,'quote':line,'file_sha256':sha(path)}
    raise AssertionError((path,needle))


def answer_text(value, unit):
    if isinstance(value,list):
        return '{'+', '.join(value)+'}'
    return str(value)+('%' if unit=='%' else '' if unit in ['비율','위치 ID','코드 값','개체 이름','인물 이름'] else ' '+unit)


def cell(s):
    return str(s).replace('|','\\|').replace('\n','<br />')


def main():
    assert sha(SOURCE)==EXPECTED_SHA
    bank=json.loads(SOURCE.read_text(encoding='utf-8'))
    worlds={w['world_id']:w for w in bank['worlds']}
    cases={c['case_id']:c for c in bank['cases']}
    prior=ROOT/'results/ct_or_clear_v02_20261114/report'
    selected=json.loads((prior/'selected_observations.json').read_text(encoding='utf-8'))
    any_lure=set(json.loads((prior/'any_lure_view.json').read_text(encoding='utf-8'))['world_ids'])
    rows=[]
    for family,(index,variant) in CHOICES.items():
        wid=f'ctclear02_{family}_{index:02d}';cid=f'{wid}__v{variant}_trap'
        w=worlds[wid];case=cases[cid];meta=INFO[family]
        assert w['partition']=='discovery' and case['role']=='trap'
        ev=[r for r in selected if r['world_id']==wid and r['variant']==variant]
        if ev:
            assert len(ev)==1
            e=ev[0];label=f"GPT-6 Luna TSP {1+e['extra_repeat_TSP']}/3" if e['model']=='openai/gpt-6-luna' else f"{e['model']} TSP {1+e['extra_repeat_TSP']}/3"
            label+=f"; CF {'정답' if e['counterfactual_outcome']=='correct' else '오답/미판정'}, P {'정답' if e['paraphrase_outcome']=='correct' else '오답/미판정'}"
        else:
            label='이 샘플의 TSP 미관찰(2026-11-14 기준)'
            if wid in any_lure:label+='; 지정 함정답 관찰은 있음'
        row={'family':family,'ko_name':meta['ko_name'],'description_ko':meta['description'],
             'shortcut_ko':meta['shortcut'],'previous_family_mapping':meta['previous'],
             'world_id':wid,'case_id':cid,'variant':variant,'partition':w['partition'],
             'english_question':case['question'],'korean_reference_translation':meta['translation'],
             'english_question_sha256':hashlib.sha256(case['question'].encode()).hexdigest(),
             'answer_kind':case['answer_spec']['kind'],'gold':case['answer_spec']['gold'],
             'lure':case['answer_spec']['lure'],'answer_unit_ko':meta['unit'],
             'gold_display':answer_text(case['answer_spec']['gold'],meta['unit']),
             'lure_display':answer_text(case['answer_spec']['lure'],meta['unit']),
             'solution_note_ko':meta['calculation'],'prior_20261114_evidence':ev,
             'prior_20261114_evidence_label':label,'korean_model_evaluation_performed':False}
        rows.append(row)
    OUT.mkdir(parents=True,exist_ok=True)
    payload={'name':'CT-OR Clear v0.2.0-dev bilingual review samples','review_date':'2026-11-15',
             'source_dataset':SOURCE.relative_to(ROOT).as_posix(),'source_sha256':EXPECTED_SHA,
             'sample_selection':'One actual discovery trap per family; observed representatives where available. No locked template sample.',
             'english_verbatim':True,'korean_status':'Reference translations for understanding, not a validated Korean benchmark release.',
             'model_evidence_scope':'Frozen 2026-11-14 three-model study; 2026-11-15 new vendor results are separate.',
             'samples':rows}
    (OUT/'samples_bilingual.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    evidences=[cite_line(ROOT/'docs/cognitive_traps_open_response_2026_11_03.md','CT-OR v1 — Cognitive Traps: Open Response'),
               cite_line(ROOT/'experiments/assets/cognitive_traps_open_response_v1_20261103/manifest.json','"name": "CT-OR v1 — Cognitive Traps: Open Response"'),
               cite_line(ROOT/'scripts/build_cognitive_traps_open_response_20261103.py','NAME = "CT-OR v1 — Cognitive Traps: Open Response"')]
    acronym={'review_date':'2026-11-15','documented_full_name':'Cognitive Traps: Open Response',
             'abbreviation_parts':{'CT':'Cognitive Traps','OR':'Open Response'},
             'original_korean_description':'주관식 추론 함정 문항집','direct_evidence':evidences,
             'korean_label_evidence':cite_line(ROOT/'docs/cognitive_traps_open_response_2026_11_03.md','주관식 추론 함정 문항집'),
             'clear_suffix_note':'Clear is a descriptive label for the newer explicit-answer branch, not another documented acronym expansion.',
             'clear_suffix_interpretation_not_verbatim_definition':True,
             'clear_evidence':cite_line(ROOT/'experiments/assets/ct_or_clear_v02_20261114/README.md','All golds are explicit numeric/entity/set values; no Cannot be determined golds.'),
             'source_dataset_sha256':EXPECTED_SHA}
    (OUT/'acronym_evidence.json').write_text(json.dumps(acronym,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    lines=['# CT-OR Clear v0.2.0-dev: 이름·유형·영한 실제 문항 검토','',
        '검토일: 2026-11-15, Asia/Seoul. 동결된 영어 v0.2.0-dev의 문항을 그대로 인용하고 이해를 위한 한국어 번역을 덧붙였다. 한국어판을 모델에서 평가하거나 영문과 동등한 함정 효과를 검증한 자료는 아니다.','',
        '## CT-OR은 무슨 뜻인가','',
        '**CT-OR = Cognitive Traps: Open Response**이다. CT는 Cognitive Traps(인지·추론 함정), OR은 Open Response(보기가 없는 주관식 응답)를 뜻한다. 초기 한국어 설명은 **주관식 추론 함정 문항집**이었다. 추정한 확장이 아니라 초기 제목·manifest·생성기에 같은 정식 이름이 기록돼 있다.','',
        '| 근거 | 기록된 원문 |','| --- | --- |']
    for e in evidences:
        lines.append(f"| [{e['path']}:{e['line']}](../{e['path']}) | `{e['quote'].strip()}` |")
    lines += ['',
        '`Clear`는 별도 약어가 아니라, 수치·개체·집합처럼 명확한 정답을 요구하도록 새로 설계한 계열을 구별하는 설명어다. 기존 제목의 OR을 다른 말로 재해석하지 않는다.','',
        '## 버전과 집계 단위를 구분하기','',
        '| 계열 | 고유 상황 수 | 의미 |','| --- | ---: | --- |',
        '| CT-OR v1 | 48 | 객관식 보기 없이 답하도록 만든 초기 주관식 계열. 4조건이 있어 언어당 192입력. |',
        '| CT-OR v2-30 | 360 | 12유형에 각 30상황을 배치. 언어당 1,440조건 입력. |',
        '| CT-OR v3 | 175 | 적응적으로 수정한 영어 계열. 유형당 30개 균형판이 아니어서 -30 표기를 제거. |',
        '| CT-OR Frontier-Observed v1.1.0 | 138 | 프론티어에서 지정 함정답을 관찰해 선별한 별도 뷰/계열. |',
        '| **CT-OR Clear v0.2.0-dev** | **144** | 과제 정의까지 바꿔 명확한 답을 요구하는 새 개발 은행. 과거 138상황을 단순 개명한 자료가 아님. |','',
        '현재 Clear는 **12유형 × 12상황 = 144고유 상황**이다. 각 유형의 8개, 총96상황은 2026-11-14 탐색에 사용했고, 나머지48상황은 미조회 표현/과제 제시 틀이다. 같은 유형·템플릿의 매개변수 변형이 모두 통계적으로 독립이라는 뜻은 아니다.','',
        '| 역할 | 바뀌는 것과 유지하는 것 | 상황당 표현 수 |','| --- | --- | ---: |',
        '| C, 대조 | T와 같은 사실·질문·정답을 중립적으로 배치. 풀이를 추가하지 않음. | 3 |',
        '| T, 함정 | 같은 사실·질문·정답에서 괄호·순서·질문 위치·반복 배치를 조절. C와 사실 반복 횟수도 맞춤. | 3 |',
        '| CF, 의미 반사실 | 사실·관계 또는 질문 대상을 바꿔 정답 변경. 144상황 모두 원래 lure가 CF의 정답. | 1 |',
        '| P, 사실 순서 반전 | 같은 사실·질문·정답을 유지하고 사실 순서를 바꿈. 독립 저자가 새로 쓴 paraphrase는 아님. | 1 |','',
        '**총 144×8 = 1,152입력 표현**이다. 모델 응답·반복·조건·번역을 새로운 상황 수로 더하지 않는다. TSP는 Trap-Sensitive Pair, 즉 같은 모델·같은 표현쌍에서 C는 정답이고 T는 사전 지정 함정답인 상황이다.','',
        '## 12유형은 무엇을 검사하는가','',
        '12개는 작업 설계 분류이며, 서로 독립인 인간 인지 기전 12개가 입증됐다는 뜻은 아니다. 특히 뒤의 네 유형은 미결정 답에 치우쳤던 이전 과제에서 질문·정답의 의미를 바꾼 것이다.','',
        '| 유형 / 현재 ID | 해야 하는 연산 | 사전 지정한 지름길 | 이전 유형과의 관계 |','| --- | --- | --- | --- |']
    for r in rows:
        lines.append(f"| {r['ko_name']} / `{r['family']}` | {r['description_ko']} | {r['shortcut_ko']} | {r['previous_family_mapping']} |")
    lines += ['',
        '기존 belief_bias는 실제로 범주 포함 관계를 주로 검사했다. 현재 category_binding도 인간의 belief bias 전체를 검증한 실험은 아니다. 타당성×내용의 그럴듯함을 교차해야 그 주장을 할 수 있다. 기존 false_premise를 현재의 명확한 개체·사건 결속 과제로 바꾼 것도 단순 문장 번역이 아니라 과제 정의 변경이다.','',
        '## 유형별 영어 원문과 한국어 참고 번역','',
        '아래 영어는 새로 만든 설명 예시가 아니라 **동결 데이터의 실제 T 입력 전체**다. 유형당 하나이며, 기존 관찰이 있는 유형은 그 문항을 골랐다. “TSP 미관찰”은 이 샘플에서 2026-11-14 세 모델 탐색의 확정 TSP가 없었다는 뜻이며, 모든 모델이 항상 정답이라는 뜻은 아니다. 새 개발사의 2026-11-15 검증 결과와는 별도 기록이다.','',
        '| 유형·실제 case ID | English — actual frozen trap input | 한국어 — 이해용 참고 번역 | 정답 / 지정 함정답 | 기존 관찰 상태 |','| --- | --- | --- | --- | --- |']
    for r in rows:
        lines.append('| '+ ' | '.join([cell(r['ko_name']+'\n`'+r['case_id']+'`'),cell(r['english_question']),cell(r['korean_reference_translation']),cell('정답: '+r['gold_display']+'\n함정답: '+r['lure_display']),cell(r['prior_20261114_evidence_label'])])+' |')
    lines += ['',
        '표의 Lynx·Heron·East4·West4·P11 같은 이름과 ID는 원문 그대로 유지했다. Lynx는 스라소니, Heron은 왜가리라는 익숙한 동물명 연상을 갖지만 원문에서는 가상 개체의 이름이다. 이 설명은 번역 문항에 새 사실을 추가한 것이 아니라 검토자를 위한 별도 주석이다. 영어의 이름 연상 효과가 한국어에서도 같다는 보장은 없다.','',
        '상태 추적 예시의 문장 제시 순서는 Next가 First보다 앞서지만 실제 사건 순서는 First/Next 표지가 정한다. 한국어도 그 제시 순서를 고치지 않고 보존했다. 괄호를 없애거나 시간 순서대로 재배열하면 원문 T 입력의 참고 번역이 아니라 다른 제시 조건이 된다.','',
        '## 정답과 함정답의 차이 검산','',
        '| 유형 | 이 샘플의 검산·오류 해석 |','| --- | --- |']
    for r in rows:lines.append(f"| {r['ko_name']} | {r['solution_note_ko']} |")
    lines += ['',
        '## 검토 결과와 남은 한계','',
        '- **정답의 명확성:** 선택12개는 필요한 기록·숫자·범위가 주어지고 수치/개체/집합의 답이 정해진다. 판정 유보를 No로 바꾼 문항들이 아니다.',
        '- **유형 중복:** 역조건부와 분모 선택은 집단 선택을, 출처 결속과 개체·사건 결속은 결속 연산을 공유한다. 12유형 정확도만으로 12개 서로 다른 내부 feature를 기대해서는 안 된다.',
        '- **수치·형식 채점:** v0.2의 일부 다른 백분율 문항은 순환소수가 정답인데 소수 자릿수를 지정하지 않았다. 원래 exact 판정과 반올림 보조 감사를 구분한다. 이 표는 가능한 한 정답을 명확하게 표시했으며 새로 원문을 고치지 않았다.',
        '- **관찰과 설계 구분:** 144개는 후보 은행이고 2026-11-14 TSP 관찰은8상황·4유형이다. 12유형 전부가 모든 프론티어 모델을 함정에 빠뜨렸다는 주장은 하지 않는다.',
        '- **일반화:** 같은 숫자·이름만 늘리는 것과 새 문장·상황/논리 구조를 늘리는 것은 다르다. 새 확장본은 기존 v0.2 및 미조회48개를 보존하고 별도 버전·군집 분할로 검증해야 한다.',
        '- **한국어 상태:** 번역은 연구자가 데이터 내용을 이해하기 위한 참고 문서다. 독립 사람의 번역/유일정답 검수 및 한국어 모델 평가를 거치기 전에는 정식 한국어 Clear benchmark라고 부르지 않는다.','',
        '## 원본과 재현 파일','',
        f'- 동결 은행: `{SOURCE.relative_to(ROOT).as_posix()}`',
        f'- 동결 SHA-256: `{EXPECTED_SHA}`',
        '- 구조화 영한 샘플: `results/ct_or_clear_review_20261115/samples_bilingual.json`',
        '- CT-OR 이름의 원문·행·파일 해시: `results/ct_or_clear_review_20261115/acronym_evidence.json`',
        '- 생성기: `scripts/build_ct_or_clear_bilingual_review_20261115.py`',
        '- 2026-11-14 결과·방법: [Clear 결과](ct_or_clear_results_20261114.md), [문헌 검토](ct_or_clear_20261114_literature.md), [연구 프로토콜](ct_or_clear_research_protocol_20261114.md).','']
    DOC.write_text('\n'.join(lines),encoding='utf-8')
    # Exact provenance checks after writing the reviewer artifact.
    saved=json.loads((OUT/'samples_bilingual.json').read_text(encoding='utf-8'))
    assert len(saved['samples'])==len(bank['families'])==12
    assert {r['family'] for r in saved['samples']}==set(bank['families'])
    for r in saved['samples']:
        assert r['english_question']==cases[r['case_id']]['question']
        assert r['gold']==cases[r['case_id']]['answer_spec']['gold']
        assert r['lure']==cases[r['case_id']]['answer_spec']['lure']
        assert r['partition']=='discovery'
        # Numerals and numeric IDs must survive translation with multiplicity.
        # This is a narrow typo check, not semantic equivalence validation.
        en_numbers=Counter(re.findall(r'\d+',r['english_question'].replace(',','')))
        ko_numbers=Counter(re.findall(r'\d+',r['korean_reference_translation'].replace(',','')))
        assert en_numbers==ko_numbers,(r['case_id'],en_numbers,ko_numbers)
    assert sha(SOURCE)==EXPECTED_SHA
    audit={'status':'PASS','source_unchanged':True,'source_sha256':EXPECTED_SHA,
           'samples':12,'unique_families':12,'all_exact_English_source_matches':True,
           'all_exact_gold_lure_matches':True,'locked_template_samples':0,
           'translation_numeric_and_numeric_ID_multisets_match':True,
           'Korean_translation_equivalence_experiment':False,
           'doc_sha256':sha(DOC),'samples_sha256':sha(OUT/'samples_bilingual.json')}
    (OUT/'review_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(audit,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
