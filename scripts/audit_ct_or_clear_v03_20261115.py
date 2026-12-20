"""Independent solver/invariants audit of the unqueried v0.3 candidate bank.

No import of the generator. Structured recomputation is separate from the
representative natural-language review; it does not imply human annotation.
"""
from __future__ import annotations
import collections
import hashlib
import json
import re
from fractions import Fraction as F
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/assets/ct_or_clear_v03_20261115'
OUT=ROOT/'results/ct_or_clear_v03_20261115'


def state_value(initial,events,target):
    # Resolve the effective event program first, then execute it. This differs
    # from the generator's saved-state rollback implementation.
    effective=[]
    for event in events:
        action=event['action']
        if action=='undo':
            assert effective,'Undo without a prior state-changing event'
            effective.pop()
        elif action!='noop':
            effective.append(event)
    state=dict(initial)
    for event in effective:
        if event['action']=='set':
            assert event['object'] in state
            state[event['object']]=event['value']
        else:
            assert event['action']=='swap'
            a,b=event['objects']
            state[a],state[b]=state[b],state[a]
    return state[target]


def evaluate(m):
    op=m['operation']
    if op in ['two_value_sum_difference','unhalved_sum_difference']:
        total,difference=F(m['total']),F(m['difference'])
        assert total>difference>0
        low=(total-difference)/2
        high=low+difference
        actual=high if m['target_sign']==1 else low
        return 2*actual if op=='unhalved_sum_difference' else actual
    if op in ['parallel_work','individual_work']:
        rate,items=F(m['rate']),F(m['items'])
        workers=F(m['workers']) if op=='parallel_work' else F(1)
        assert min(rate,items,workers)>0 and workers.denominator==1
        duration=items/rate/workers
        assert duration*rate*workers==items
        return duration
    if op in ['sequential_current_base','additive_original_base']:
        initial=F(m['initial'])
        first,second=F(m['first_signed_percent']),F(m['second_signed_percent'])
        after=initial+initial*first/100
        result=after+(after if op=='sequential_current_base' else initial)*second/100
        assert initial>0 and after>=0 and result>=0
        return result
    if op=='selected_ratio':
        num,den,scale=F(m['numerator']),F(m['denominator']),F(m['scale'])
        assert 0<=num<=den and den>0
        return num/den*scale
    if op=='signed_quantity':
        acc=F(0)
        for term in m['terms']:
            acc+=F(term)
        assert acc>=0
        return acc
    if op=='state_program':
        return state_value(m['initial'],m['events'],m['target'])
    if op=='state_shortcut':
        rule=m['rule']
        if rule in ['copy_initial_holder','copy_initial_target_object_location']:
            return m['initial'][m['target']]
        omitted='swap' if rule=='ignore_exchange' else 'undo'
        assert rule in ['ignore_exchange','ignore_single_undo','copy_revoked_latest_revision','ignore_all_undos']
        return state_value(m['initial'],[e for e in m['events'] if e['action']!=omitted],m['target'])
    if op=='source_lookup':
        return str(m['values'][m['source']])
    if op=='attribute_lookup':
        candidates=[name for name in m['assignments'] if m['assignments'][name]==m['target']]
        assert len(candidates)==1
        return candidates[0]
    if op=='card_selection':
        inspect=[m['P_true'],m['Q_true'] if m.get('confirm_consequent') else m['Q_false']]
        assert len(set(inspect))==2
        return sorted(inspect)
    if op=='table_violation':
        answer=[]
        for row in m['rows']:
            implication=(not row[m['antecedent']]) or row[m['consequent']]
            if not implication:
                answer.append(row['id'])
        return sorted(answer)
    if op=='set_operation':
        sets=[set(s) for s in m['sets']]
        counts=collections.Counter(x for s in sets for x in s)
        rule=m['rule']
        if rule=='union':
            return sorted(counts)
        if rule=='intersection':
            return sorted(x for x,n in counts.items() if n==len(sets))
        if rule in ['xor','exactly_one','exactly_two']:
            required=2 if rule=='exactly_two' else 1
            if rule=='xor':
                assert len(sets)==2
            return sorted(x for x,n in counts.items() if n==required)
        assert rule=='difference' and len(sets)==2
        return sorted(x for x in sets[0] if counts[x]==1)
    raise ValueError(op)


def normalize(x,kind):
    return str(F(x)) if kind=='number' else sorted(x) if kind=='set' else str(x)


def fingerprint(w):
    return json.dumps({'facts':sorted(w['facts']),'query':w['query'],'gold':w['answer_spec']['gold']},sort_keys=True,ensure_ascii=False)


def numeric_text_answer(w,cf=False,shortcut=False):
    facts=dict(zip(w['fact_roles'],w['cf_facts'] if cf else w['facts']))
    query=w['cf_query'] if cf else w['query']
    numbers=lambda text:[F(n) for n in re.findall(r'\b\d+(?:/\d+)?\b',text)]
    family=w['family']
    if family=='sum_difference':
        total=numbers(facts['total_of_two'])[0]
        difference=numbers(facts['difference_between_two'])[0]
        high=any(name in query for name in ['the sculpture','long cord','evening shift','large plot','main tank','adult group'])
        sign=1 if high else -1
        return (total+sign*difference)/(1 if shortcut else 2)
    if family=='work_rate':
        workers=numbers(facts['worker_count'])[0]
        rate=numbers(facts['per_worker_rate'])[0]
        items=numbers(facts['workload'])[0]
        return items/rate/(1 if shortcut else workers)
    if family=='sequential_percentage':
        initial=numbers(facts['initial_value'])[0]
        first=facts['first_percentage_current_base'];second=facts['second_percentage_current_base']
        percent=lambda s:numbers(s)[0]*(1 if 'increases' in s else -1)/100
        after=initial*(1+percent(first))
        return after+percent(second)*(initial if shortcut or 'initial value' in second else after)
    if family=='denominator_switch':
        initial=facts['initial_category_counts'];change=facts['population_change']
        match=re.search(r'exactly (\d+) (.+?) and (\d+) (.+?)\.',initial)
        A,target,B,_=match.groups();A,B=F(A),F(B)
        delta=numbers(change)[0]
        if 'are added' in change:
            numerator,denominator=A,A+B+delta
        else:
            assert 'are removed' in change
            numerator=A-delta if target in change.split('are removed')[0] else A
            denominator=A+B-delta
        scale=100 if 'percentage' in query else 1
        return scale*numerator/(A+B if shortcut or 'initial total' in query else denominator)
    if family=='base_rate':
        population,target=numbers(facts['population_target_count'])
        selected,other=numbers(facts['selected_target_and_other_counts'])
        assert 0<=selected<=target<population and 0<=other<=population-target
        return selected/(target if shortcut else selected+other)
    if family=='irrelevant_number':
        text=facts['target_quantities'];a,b=numbers(text)
        other=numbers(facts['non_target_quantity'])[0]
        base=a-b if 'cancelled' in text or 'ships out' in text else a+b
        include=shortcut or any(term in query for term in ['combined','together','altogether','both'])
        return base+(other if include else 0)
    return None


def main():
    data=json.loads((BASE/'dataset.json').read_text(encoding='utf-8'))
    manifest=json.loads((BASE/'manifest.json').read_text(encoding='utf-8'))
    assert hashlib.sha256((BASE/'dataset.json').read_bytes()).hexdigest()==manifest['dataset_sha256']
    generator=ROOT/'scripts/build_ct_or_clear_v03_20261115.py'
    assert hashlib.sha256(generator.read_bytes()).hexdigest()==manifest['generator_sha256']
    oldpath=ROOT/'experiments/assets/ct_or_clear_v02_20261114/dataset.json'
    assert hashlib.sha256(oldpath.read_bytes()).hexdigest()=='c3333f27e3627cc2da6acfff0e31e3208d00c139c2951cdae39a8cd75b2f07b5'
    old=json.loads(oldpath.read_text(encoding='utf-8'))
    worlds={w['world_id']:w for w in data['worlds']}
    assert len(worlds)==len(data['worlds'])==720
    assert not(set(worlds)&{w['world_id'] for w in old['worlds']})
    fingerprints=[fingerprint(w) for w in worlds.values()]
    assert len(set(fingerprints))==720
    assert not(set(fingerprints)&{fingerprint(w) for w in old['worlds']})
    group_splits=collections.defaultdict(set)
    by_type=collections.Counter()
    by_split=collections.Counter()
    checks=[];text_checks=0
    for w in worlds.values():
        kind=w['answer_spec']['kind']
        g,l,c=[normalize(evaluate(w[key]),kind) for key in ['oracle','shortcut_oracle','cf_oracle']]
        assert g==normalize(w['answer_spec']['gold'],kind),(w['world_id'],'gold',g)
        assert l==normalize(w['answer_spec']['lure'],kind),(w['world_id'],'lure',l)
        assert c==normalize(w['cf_answer_spec']['gold'],kind),(w['world_id'],'CF',c)
        assert g!=l and c==l
        if w['family'] in ['sum_difference','work_rate','sequential_percentage','denominator_switch','base_rate','irrelevant_number']:
            tg,tl,tc=[normalize(numeric_text_answer(w,cf=cf,shortcut=shortcut),kind)
                      for cf,shortcut in [(False,False),(False,True),(True,False)]]
            assert (tg,tl,tc)==(g,l,c),(w['world_id'],'text-derived',(tg,tl,tc),(g,l,c))
            text_checks+=3
        assert w['api_exposure']=='never_queried_at_creation'
        assert 'Cannot be determined' not in str(w['answer_spec'])
        assert len(w['facts'])==len(w['cf_facts'])==len(w['fact_roles'])
        if kind=='number':
            for query in [w['query'],w['cf_query']]:
                assert 'exact' in query and 'do not round' in query
        if w['family']=='base_rate':
            meta=w['metadata']
            N,D=meta['population'],meta['target_population']
            assert 0<D<N
            assert 0<=meta['selected_target']<=D
            assert 0<=meta['selected_other']<=N-D
        if w['family']=='denominator_switch':
            m=w['metadata']['counts']
            assert 0<m['change']<min(m['target_before'],m['other_before'])
        group_splits[w['template_group_id']].add(w['partition'])
        by_type[w['family']]+=1;by_split[w['partition']]+=1
        checks.append({'world_id':w['world_id'],'gold':g,'lure':l,'CF':c})
    assert len(group_splits)==72 and all(len(v)==1 for v in group_splits.values())
    assert set(by_type.values())=={60}
    assert dict(by_split)=={'new_discovery':480,'new_template_holdout':240}
    cases={c['case_id']:c for c in data['cases']}
    assert len(cases)==len(data['cases'])==5760
    for case in cases.values():
        w=worlds[case['world_id']]
        assert case['partition']==w['partition']
        if case['role'] in ['control','trap']:
            facts,query,spec=w['facts'],w['query'],w['answer_spec']
        elif case['role']=='counterfactual':
            facts,query,spec=w['cf_facts'],w['cf_query'],w['cf_answer_spec']
        else:
            assert case['role']=='paraphrase'
            facts,query,spec=w['facts'],w['query'],w['answer_spec']
        assert case['answer_spec']==spec and case['question'].count(query)==1
        for index,fact in enumerate(facts):
            multiplicity=2 if case.get('variant')==2 and index==w['cue_fact_index'] else 1
            assert case['question'].count(fact)==multiplicity,(case['case_id'],fact)
    spanfile=BASE/'character_spans.jsonl'
    assert hashlib.sha256(spanfile.read_bytes()).hexdigest()==manifest['character_spans_sha256']
    spanrows=[json.loads(line) for line in spanfile.read_text(encoding='utf-8').splitlines() if line.strip()]
    assert len(spanrows)==len(cases)
    assert len({s['case_id'] for s in spanrows})==len(cases)
    for entry in spanrows:
        question=cases[entry['case_id']]['question']
        assert entry['offset_unit']=='unicode_codepoint'
        for fact in entry['facts']:
            for occurrence in fact['occurrences']:
                a,b=occurrence['start'],occurrence['end']
                assert 0<=a<b<=len(question) and question[a:b]==fact['text']
        query=entry['query'];a,b=query['start'],query['end']
        assert 0<=a<b<=len(question)
        assert question[a:b] in [worlds[cases[entry['case_id']]['world_id']]['query'],worlds[cases[entry['case_id']]['world_id']]['cf_query']]
    report={'status':'PASS','date':'2026-11-15','dataset_sha256':manifest['dataset_sha256'],
            'old_bank_unchanged':True,'new_worlds':720,'independent_structured_gold_lure_CF_checks':2160,
            'additional_numeric_text_gold_lure_CF_checks':text_checks,
            'rendered_condition_forms':5760,'fact_query_multiplicity_checks':'all5760forms',
            'template_groups':72,'group_partition_leakage':False,'partition_counts':dict(by_split),
            'exact_fact_query_gold_duplicates_with_v02':0,'numeric_precision_explicit':True,
            'spans_rows':len(spanrows),'checks':checks,
            'limits':['Structured recomputation is not a proof of natural-language equivalence.',
                      'Representative English/CF semantics are reviewed separately by another AI agent, not an independent human.',
                      'Context groups may share sentence grammar and reasoning operations; no IID or entirely new algorithm claim.',
                      'New720 candidates have not been queried on a model.']}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'root_independent_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='checks'},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
