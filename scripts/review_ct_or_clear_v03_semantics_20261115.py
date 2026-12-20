"""Record the independent AI natural-language review of 72 expansion frames.

No generator import, no API calls, and no claims of independent human annotation.
The full computational answer audit is performed separately by the root agent.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'experiments/assets/ct_or_clear_v03_20261115/dataset.json'
OUT=ROOT/'results/ct_or_clear_v03_20261115'
DOC=ROOT/'docs/ct_or_clear_v03_semantic_review_20261115.md'

NOTES={
 'sum_difference':('Two values are fixed by an explicit total and positive difference; the question identifies the larger or smaller target. Halving the sum-plus/minus-difference is required.',
    'Changing the total preserves the two-value relation and makes the old unhalved numerical answer correct.',
    'Six relation/context wordings, one core two-value equation; larger/smaller query direction is counterbalanced.'),
 'work_rate':('Worker count, each worker rate, total workload, simultaneous start, equal division, and absence of shared bottlenecks determine an exact parallel duration.',
    'Replacing active workers with one makes the old individual-rate duration correct without contradicting workload or rate.',
    'Six domains/time units now use distinct active, flow, relative-clause, output-noun and passive rate frames after review; the parallel-rate algorithm remains shared.'),
 'sequential_percentage':('First/Second markers define the update order even when facts are reordered; both original percentages explicitly use the immediately preceding value.',
    'Replacing only the second reference base with the stated initial value makes signed-percentage addition correct. The CF is a semantic base change, not a surface paraphrase.',
    'Four sign combinations across six domains, but a shared sequential-scale algorithm and similar sentence skeleton.'),
 'denominator_switch':('Initial category counts and a single explicit add/remove operation determine the final numerator and denominator. Counts stay nonnegative.',
    'The CF question explicitly requests the initial total as denominator while retaining the final target count. It therefore legitimately makes the old shortcut answer correct.',
    'Three population-update programs (remove other, add other, remove target), fraction/percentage query forms, six domains.'),
 'base_rate':('The question asks target among selected/unselected items. Summing selected target and selected other counts is valid only for disjoint categories; final text now states complementary labels.',
    'Changing selected-other count to target-population minus selected-target makes the queried posterior equal the old forward conditional, with physically possible counts.',
    'Six inspection/filter domains and selected versus unselected representations; shared conditional-ratio calculation.'),
 'irrelevant_number':('Question scope explicitly separates today/yesterday, trays, desks, queues, walks, or warehouses; only target quantities enter the sum or difference.',
    'The CF explicitly asks the combined scope, making inclusion of the formerly irrelevant amount correct.',
    'Six target/non-target contexts, including addition and subtraction, with a shared scope-selection principle.'),
 'state_tracking':('Clock times, First/Next markers, numbered moves or numbered revisions explicitly define event order. Only the named object and explicitly undone events are updated.',
    'Transfer destination, cancellation or undo instructions change without changing the meaning of the remaining events. Where needed the CF question removes an obsolete after-undo phrase.',
    'Transfer chains, swaps, single undo, two-object exchanges, revision rollback and double undo. Single undo and revision rollback share an event program.'),
 'reported_claim':('The requested source is named explicitly. Competing sources can disagree without making an according-to-source question ambiguous; quotation is not independent corroboration.',
    'Both source values are swapped; the queried source remains fixed and the quotation dependency remains consistent.',
    'Six source/domain pairs now use explicit report, prepositional source, quotation, passive entry, relative clause and value-first syntax; the lookup operation remains shared.'),
 'rule_violation_search':('Hidden-card tasks request the smallest necessary inspection set: P-true and Q-false. Full-table tasks instead request actual P-and-not-Q violations.',
    'Reversing consequent polarity or reversing implication direction changes exactly which cards or rows are required; old lure becomes a valid answer.',
    'Three hidden-card domains and three fully observed table domains; two representation/operator families rather than six independent inference algorithms.'),
 'finite_set_scope':('Complete member lists determine XOR, two/three-way intersection, exactly-two, exactly-one or difference. Set order is irrelevant and common members are not counted twice.',
    'The CF explicitly asks union, rather than silently changing the meaning of exactly one/every/difference.',
    'Six scope/representation groups include five set operations; not six real-world domains, since the actual text uses the same abstract groups.'),
 'category_binding':('An explicit fictional mapping determines a unique property/label answer; statements override ordinary material/species/colour/day/place/command associations.',
    'The two assignments are swapped under the same query. Domain-exhaustiveness and uniqueness statements remain consistent.',
    'Six lexical-prior conflict domains; they share attribute binding. This is not a factorial human belief-bias experiment.'),
 'presupposition_entity_substitution':('The question explicitly names the complete verified ledger, so an incompatible draft attribution cannot determine its answer. The two events and their actors remain distinguishable.',
    'Actor assignments in verified records and the competing attribution are swapped consistently; no nonexistent-event question is forced into a number answer.',
    'Six event domains largely share one source-prioritized entity-binding skeleton; not six new syntactic algorithms.'),
}

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    bank=json.loads(DATA.read_text(encoding='utf-8'))
    manifest=json.loads((DATA.parent/'manifest.json').read_text(encoding='utf-8'))
    assert sha(DATA)==manifest['dataset_sha256']
    assert len(bank['worlds'])==720 and len(bank['cases'])==5760
    cases={c['case_id']:c for c in bank['cases']}
    alltext='\n'.join(c['question'] for c in bank['cases'])
    # These actual pre-freeze ambiguities were raised by this reviewer.
    assert ' unmarked parts' not in alltext
    assert ' sealed vials' not in alltext
    assert 'unscratched' in alltext and 'non-leaking' in alltext
    assert 'moves right the target' not in alltext and 'moves left the target' not in alltext
    old_path=ROOT/'_workspace/ct_or_clear_v03_20261115/candidate_4512_before_CF_grammar_fix/dataset.json'
    copyedit={}
    if old_path.exists():
        old=json.loads(old_path.read_text(encoding='utf-8'))
        old_worlds={w['world_id']:w for w in old['worlds']}
        for w in bank['worlds']:
            for key in ['oracle','shortcut_oracle','cf_oracle','answer_spec','cf_answer_spec','partition']:
                assert w[key]==old_worlds[w['world_id']][key]
        old_cases={c['case_id']:c for c in old['cases']}
        changed=[c for c in bank['cases'] if c['question']!=old_cases[c['case_id']]['question']]
        assert len(changed)==60
        assert all(c['family']=='work_rate' and c['role']=='counterfactual' for c in changed)
        for c in changed:
            assert 'starts alone and operates at the stated rate' in c['question']
            assert 'exactly 1' in c['question'] or 'Exactly 1' in c['question']
        copyedit={'prior_dataset_sha256':sha(old_path),'changed_CF_inputs':60,
                  'changed_CF_representatives_read':6,'other_5700_questions_unchanged':True,
                  'all_oracle_gold_lure_partition_values_unchanged':True}
    representatives=[]
    for family in bank['families']:
        for g in range(1,7):
            parameter=1 if g%2 else 2
            wid=f'ctclear03_{family}_g{g}_{parameter:02d}'
            w=next(w for w in bank['worlds'] if w['world_id']==wid)
            c=cases[wid+'__v0_trap']
            reasoning,cf_reasoning,diversity=NOTES[family]
            representatives.append({'world_id':wid,'family':family,'context_or_representation_group':w['context_family_id'],
                'partition':w['partition'],'english_trap_sha256':hashlib.sha256(c['question'].encode()).hexdigest(),
                'english_trap':c['question'],'cf_facts':w['cf_facts'],'cf_query':w['cf_query'],
                'natural_language_interpretation_check':reasoning,'CF_interpretation_check':cf_reasoning,
                'diversity_interpretation':diversity,'review_result':'no unresolved gold/lure/CF semantic ambiguity identified',
                'review_method':'AI reading of actual English facts/query/CF and comparison with structured operation. Not a separate human annotation or the all720 computational solver audit.'})
    assert len(representatives)==72 and len({r['world_id'] for r in representatives})==72
    findings=[
      {'id':'S01','severity':'blocking before correction','issue':'scratched/unmarked and leaking/sealed categories were not intrinsically disjoint, while the posterior denominator summed their selected counts.',
       'resolution':'Final text uses scratched/unscratched and leaking/non-leaking; complementary-category checks passed.'},
      {'id':'S02','severity':'wording','issue':'Artificial command text could say moves right the target or moves left the target.',
       'resolution':'Final rendered text no longer contains those unnatural word orders; the explicit dictionary mapping still defines the answer.'},
      {'id':'S03','severity':'interpretation','issue':'One context-specific syntax ID per domain could overstate grammar/algorithm diversity in parallel-rate, source and entity lookup tasks.',
       'resolution':'Work-rate and source tasks were revised to use multiple actual sentence frames. Entity/event lookup retains a shared frame, now reported explicitly by grammar-group metadata. No claim of six new algorithms.'},
      {'id':'S04','severity':'metadata','issue':'Finite-set context names suggested tools/networks/colour domains absent from the abstract group prompts.',
       'resolution':'Final context IDs name the actual set scopes/representations rather than absent tools/network domains.'},
      {'id':'S05','severity':'metadata','issue':'Category assignment facts and domain/override rules need distinct semantic-role labels for future token alignment.',
       'resolution':'Final category fact roles distinguish density rule, explicit scores/assignments and domain/name-override text; future token alignment still must check actual text.'},
      {'id':'S06','severity':'copyedit','issue':'Single-worker work-rate counterfactuals retained plural worker nouns/are and plural parallel-work assumptions.',
       'resolution':'Final CF copyedit explicitly states one singular worker/unit starting alone at the same rate. Six changed context representatives were read; sixty changed CF questions and unchanged oracles/answers/partitions were checked.'}
    ]
    report={'date':'2026-11-15','status':'PASS_WITH_SCOPE_LIMITS','reviewer':'independent AI child agent; not independent human annotation',
      'source_dataset_sha256':manifest['dataset_sha256'],'reviewed_representative_worlds':72,'context_or_representation_groups':72,
      'selection':'For group g1..g6, parameter1 for odd groups and parameter2 for even groups; all12 task families; actual T0 and CF text read.',
      'all720_computational_gold_audit_claim':False,'new_model_calls_performed':0,
      'known_pre_freeze_findings':findings,'representatives':representatives,
      'final_CF_copyedit_followup':copyedit,
      'limits':['All720 natural-language situations were not individually read by an independent human.',
         'Context/generalization is broader than numbers-only cloning and revised work/source frames vary syntax, but family operators are shared and entity/event lookup keeps a common skeleton.',
         'Holding out context/template groups is not equivalent to holding out reasoning algorithms.',
         'Old/new exact fingerprint nonoverlap does not prove semantic independence or novelty of every instance.',
         'C/T exact fact/query multiset equality is not a proof of identical pragmatic reading difficulty.',
         'P is fact-order reversal, and no observed TSP evidence is implied for the new bank.']}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'semantic_review.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    lines=['# CT-OR Clear v0.3.0-dev: 자연어·반사실 독립 검토','',
      '검토일: 2026-11-15. 생성기를 작성한 에이전트와 다른 AI 에이전트가 12유형×6맥락/표현군의 실제 영어 함정 T0 및 CF를 읽었다. **72대표 상황의 AI 검토이며 독립 사람 검수나 720상황 전체의 자연어 전수 검수는 아니다.** 모델/API 호출은 없었다.','',
      f"최종 검토 은행 SHA-256: `{manifest['dataset_sha256']}`.",'',
      '## 판단','',
      '수정된 최종 후보의 대표72개에서 미해결 정답·지정 함정답·CF 의미 모호성은 발견하지 못했다. 물리적으로 불가능한 제거량, 서로 맞지 않는 사건 순서, 질문 출처 불명확, 존재하지 않는 사건을 억지로 수치화한 사례도 대표군에서는 발견하지 못했다. 전체720개의 수치·집합·프로그램 답 검산은 별도 독립 계산 감사와 결합해야 한다.','',
      '## 동결 전 수정해야 했던 실제 문제','',
      '| 문제 | 이유와 처리 |','| --- | --- |',
      '| 기저율 범주의 비배타성 | scratched/unmarked, leaking/sealed는 겹칠 수 있는데 oracle은 선택된 두 집단을 합산했다. 생성 담당자에게 보고했고 최종본의 unscratched/non-leaking 표현을 확인했다. |',
      '| 인공 명령의 어색한 어순 | LEFT/RIGHT의 moves right the target 같은 표현을 발견해 담당자에게 전달했다. 최종 실제 입력에서 해당 어순이 남지 않았는지 검사했다. |',
      '| 맥락 수와 문법 수의 혼동 | 초기 작업률·출처·개체 결속은 소재만 바꾼 공통 문장 골격이 주였다. 최종 작업률·출처는 실제 능동·수동·인용·관계절 등 문장 틀을 넓혔고, 개체 결속의 공유 문법은 별도 메타데이터로 명시했다. 추론 알고리즘까지 새롭다는 뜻은 아니다. |',
      '| 집합 맥락 ID와 실제 문항의 차이 | 실제 추상 Group 명단에 없던 도구·네트워크 같은 이름을 실제 범위 연산을 나타내는 ID로 교정했다. |',
      '| 범주 문항의 역할 메타데이터 | 최종본은 명시적 배정·점수와 domain/override 규칙을 구분한다. 향후 rule_end 같은 SAE 정렬은 필드 이름만 믿지 말고 실제 문장 역할도 확인해야 한다. |','',
      '최종 CF 문법 교정도 확인했다. 이전4512 후보에서 발견한 작업률 CF의 1 ... are/plural 표현은 단수 명사·동사 및 해당 한 단위가 혼자 같은 속도로 작동한다는 문장으로 바뀌었다. 변경된6맥락 대표 CF를 다시 읽었고, 총60개 CF 질문만 바뀌었으며 나머지5,700질문과 모든 oracle·gold·lure·분할이 같음을 별도로 비교했다. 기존72대표 검토를 승계하며 새로운720문항 전수 자연어 검수를 했다고 주장하지 않는다.','',
      '## 유형별 의미·다양성 검토','',
      '| 유형 | 자연어에서 정답을 정하는 것 | CF가 원래 함정답을 정답으로 만드는 방식 | 다양성의 범위 |','| --- | --- | --- | --- |']
    ko={'sum_difference':'합계·차이','work_rate':'병렬 작업률','sequential_percentage':'순차 백분율','denominator_switch':'분모 전환','base_rate':'역조건부·기저율','irrelevant_number':'무관 수치','state_tracking':'상태 갱신','reported_claim':'출처 결속','rule_violation_search':'조건 규칙 검사','finite_set_scope':'유한 집합 범위','category_binding':'범주·내용 충돌','presupposition_entity_substitution':'개체·사건 결속'}
    ko_notes={
      'sum_difference':('합계·양의 차이와 대상의 크고 작음이 명시됨.','합계를 바꾸어 원래 나누기2를 생략한 수가 실제 대상 값이 됨.','6관계/소재 표현, 같은 두 값 연립 구조.'),
      'work_rate':('기계 수·각자 속도·전체량·동시 시작·균등 분배·병목 없음.','기계 수를1로 바꾸어 개인 속도 계산이 맞아짐.','6소재·단위와 수정된 능동·유량·관계절·명사구·수동 구문; 병렬 속도 연산은 공유.'),
      'sequential_percentage':('First/Second와 매번 직전 값이라는 기준량.','두 번째 변화의 기준만 최초 값으로 바꿈.','4부호 조합, 6소재, 같은 순차 스케일 연산.'),
      'denominator_switch':('초기 두 집단과 명시적 추가/제거 후의 현재 집단.','질문이 최종 대상 수를 최초 전체 수로 나누도록 명시적으로 바뀜.','3개 집단 갱신 프로그램, 분수/백분율, 6소재.'),
      'base_rate':('서로 배타적인 대상/비대상 중 선택·비선택 수.','선택된 비대상 수를 바꾸어 posterior가 원래 forward 비율과 같아짐.','6검사 소재, 선택/비선택 표현, 같은 조건비율 계산.'),
      'irrelevant_number':('기간·장소·집단에 대한 질문 범위.','범위를 합친 질문으로 바꾸어 원래 무관 수치도 포함해야 함.','6범위 맥락, 더하기/빼기.'),
      'state_tracking':('시각·First/Next·이동/개정 번호와 명시된 undo 범위.','대상·취소·undo 프로그램을 일관되게 변경.','전달·교환·undo·이중교환·rollback·이중undo; 일부는 같은 프로그램.'),
      'reported_claim':('질문이 특정 출처를 명시; 다른 출처와 불일치해도 조회 답은 정해짐.','출처 값을 서로 교환하고 인용 의존성은 유지.','6출처 소재, 숫자/코드·질문 출처 교차와 보고/인용/수동/관계절/값 선두 구문; 조회 연산은 공유.'),
      'rule_violation_search':('숨은 카드의 최소 검사 집합 또는 완전한 표의 실제 위반 항목.','결과 극성이나 조건 방향을 뒤집음.','카드3맥락+완전표3맥락, 두 주요 표현/연산 계열.'),
      'finite_set_scope':('완전한 명단과 정확한 소속 범위.','질문 범위를 합집합으로 명시적으로 변경.','XOR·교집합·정확히둘·정확히하나·차집합; 6현실 소재라고 하지 않음.'),
      'category_binding':('친숙한 이름의 뜻보다 명시적 가상 배정·정의가 우선.','두 속성 배정을 교환.','물성·색·종·요일·지명·명령의 6연상충돌 소재; 같은 속성 결속.'),
      'presupposition_entity_substitution':('완전 검증 장부가 질문 출처로 명시됨.','실제 사건 인물과 경쟁 귀속을 함께 교환.','6사건 소재, 주로 같은 출처 우선 개체 결속 골격.'),
    }
    for family in bank['families']:
      lines.append('| '+ko[family]+' | '+' | '.join(ko_notes[family])+' |')
    lines += ['',
      'CF의 변경이 사실이 아니라 질문 범위인 경우도 있다. 이는 올바른 의미 개입이지만, 동일한 질문을 유지한 표현 효과로 해석해서는 안 된다. 구조화 semantic_edit와 함께 분석해야 한다.','',
      '## 분할·통계·논문 범위','',
      '새 은행720개는 기존144개를 새 이름으로 복사한 것이 아니라 별도 생성한 고유 상황이다. 단, exact fingerprint가 겹치지 않는다는 사실만으로 추론 알고리즘까지 새롭거나 표본들이 통계적으로 독립이라는 뜻은 아니다. 480새 discovery와240새 맥락/표현군 holdout은 같은 유형 연산을 공유한다. 맥락 일반화·새 구문 일반화·새 연산 일반화를 분리해 보고해야 한다.','',
      '상황당 C/T의 세 배치, CF, P를 독립 상황으로 더하지 않는다. P는 사실 순서 반전이며 독립적으로 새로 쓴 문장 변형이 아니다. 문자 span은 유니코드 코드포인트 기준이며 tokenizer별 토큰 번호가 아니다. 유형·층·feature 분석에는 실제 문장의 역할과 단위도 다시 확인해야 한다.','',
      '새 은행은 API 미조회 후보이다. 이 문서의 품질 검토만으로 새 TSP·사람과 같은 인지 기전·프론티어 공통 취약성을 입증하지 않는다. 독립 사람의 의미·유일정답 검수와 별도 고정 모델 실험이 다음 단계다.','',
      '상세72대표 문항·CF·질문 hash와 검토 범위는 `results/ct_or_clear_v03_20261115/semantic_review.json`에 저장했다.','']
    DOC.write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'status':report['status'],'source_sha256':report['source_dataset_sha256'],'representatives':len(representatives),'doc':str(DOC)},ensure_ascii=False))

if __name__=='__main__':main()
