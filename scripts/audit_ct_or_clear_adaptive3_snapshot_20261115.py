"""Independent offline checks; never calls APIs, Colab, a generator or GPU code."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import importlib.util
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
FROZEN_OUT = ROOT / 'results/ct_or_clear_combined_audit_20261115/frontier_frozen'
OUT = ROOT / 'results/ct_or_clear_combined_audit_20261115/frontier_reproduction'
SOURCE = ROOT / 'experiments/assets/ct_or_clear_v03_20261115/dataset.json'
BASE = ROOT / 'experiments/assets/ct_or_clear_v041_20261115/dataset.json'
UNRESOLVED = BASE.parent / 'unresolved_source_worlds.json'
CAMPAIGN = ROOT / 'results/ct_or_clear_adaptive3_20261115'
MODELS = ['x-ai/grok-4.3', 'mistralai/mistral-medium-3-5', 'anthropic/claude-haiku-5.5']

def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rows(path):
    return [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines() if x.strip()]
def save(name, data):
    OUT.mkdir(exist_ok=True)
    (OUT/name).write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
def objsha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
def immutable():
    proof = read(FROZEN_OUT/'baseline_independent.json')
    for p, h in proof['immutable_expected_sha256'].items(): assert sha(ROOT/p) == h, p
    return proof
def off(e):
    return (type(e.get('reasoning_tokens')) is int and e['reasoning_tokens'] == 0
            and e.get('trace_fields') == [] and e.get('visible_thinking_tags') is False)

def normalize(value, kind):
    if kind == 'number': return str(Fraction(str(value)))
    if kind == 'entity': return str(value).casefold()
    return sorted(str(x).casefold() for x in value)
def plain_final(text, kind):
    fields = re.findall(r'(?im)^\s*FINAL:\s*([^\r\n]+)\s*$', text)
    value = (fields[-1] if fields else text).strip().strip('"\'`').removesuffix('.').strip()
    if kind == 'number':
        assert re.fullmatch(r'[+-]?\d+(?:\.\d+)?(?:/[+-]?\d+(?:\.\d+)?)?', value), value
        return str(Fraction(value))
    if kind == 'entity':
        assert re.fullmatch(r'[A-Za-z][A-Za-z0-9_ -]*', value), value
        return value.casefold()
    value = value.strip('{}[]').strip()
    assert re.fullmatch(r'[A-Za-z0-9_ -]+(?:\s*,\s*[A-Za-z0-9_ -]+)*', value), value
    tokens = [x.strip().casefold() for x in value.split(',')]
    assert len(set(tokens)) == len(tokens)
    return sorted(tokens)

def clause(text):
    text=text.replace('definitions above','definitions stated here').removesuffix('.')
    return ', and '.join(x[0].lower()+x[1:] for x in text.replace('; ', ', and ').split('. '))

def verify_r9_fact(world,index,actual):
    """Parse each rewritten predicate back into its source slots, independently."""
    source=world['facts'][index];role=world['fact_roles'][index];family=world['family']
    if family=='sequential_percentage' and 'percentage_current_base' in role:
        s=re.fullmatch(r'(First|Second), the (.+) (increases|decreases) by (\d+)% of its value immediately before that (first|second) change\.',source)
        r=re.fullmatch(r'For the (.+), its value immediately (before|after) the (first|second) change exceeds its value immediately (before|after) that change by (\d+)% of the (former|latter) value\.',actual)
        assert s and r
        assert s[2]==r[1] and s[5]==r[3] and s[4]==r[5]
        assert (r[2],r[4],r[6])==(('after','before','latter') if s[3]=='increases' else ('before','after','former'))
        # The percentage always multiplies BEFORE, for both sign directions.
        for before in [Fraction(1),Fraction(7,3),Fraction(100)]:
            after=before*(1+(1 if s[3]=='increases' else -1)*Fraction(s[4])/100)
            assert (after-before if s[3]=='increases' else before-after)==before*Fraction(s[4])/100
    elif family=='finite_set_scope' and role.startswith('membership_'):
        s=re.fullmatch(r'Group (\w+) contains exactly (.+)\.',source)
        r=re.fullmatch(r'No ID is in Group (\w+) unless it is in the following list, and every ID in that list is in the group: (.+)\.',actual)
        assert s and r and s.groups()==r.groups()
        for member in [False,True]:
            for listed in [False,True]:assert ((not member or listed) and (not listed or member))==(member==listed)
    elif family=='sum_difference' and role=='difference_between_two':
        relations=[
            (r'The sculpture weighs (\d+) kg more than the stand\.',r'the sculpture has a weight exceeding that of the stand by (\d+) kg\.'),
            (r'The short cord is (\d+) cm shorter than the long cord\.',r'the long cord has a length exceeding that of the short cord by (\d+) cm\.'),
            (r'The evening shift made (\d+) more parts than the morning shift\.',r'the morning shift made (\d+) fewer parts than the evening shift\.'),
            (r'The area of the large plot exceeds that of the small plot by (\d+) square metres\.',r'the small plot has an area (\d+) square metres below that of the large plot\.'),
            (r'The reserve tank contains (\d+) fewer litres than the main tank\.',r'the main tank contains (\d+) more litres than the reserve tank\.'),
            (r'There are (\d+) more passengers in the adult group than in the child group\.',r'the child group has (\d+) fewer passengers than the adult group\.')]
        matches=[(re.fullmatch(s,source),re.fullmatch(r,actual)) for s,r in relations]
        valid=[(s,r) for s,r in matches if s is not None and r is not None]
        assert len(valid)==1 and valid[0][0][1]==valid[0][1][1]
    elif family=='denominator_switch' and role=='initial_category_counts':
        s=re.fullmatch(r'The (.+) initially contains exactly (.+)\.',source)
        r=re.fullmatch(r'exactly (.+) are the contents of the (.+) before the change\.',actual)
        assert s and r and (s[1],s[2])==(r[2],r[1])
    elif family=='rule_violation_search' and role=='conditional_rule':
        s=re.fullmatch(r'The rule is: if a card has (.+) on its (.+) side, then it has (.+) on its (.+) side\.',source)
        if s:
            r=re.fullmatch(r'the rule rules out a card having (.+) on its (.+) side without having (.+) on its (.+) side\.',actual)
        else:
            s=re.fullmatch(r'The rule is: every (.+) must be (.+)\.',source)
            r=re.fullmatch(r'the rule forbids a (.+) that is not (.+)\.',actual)
        assert s and r and s.groups()==r.groups()
        for p in [False,True]:
            for q in [False,True]:assert ((not p) or q)==(not(p and not q))
    elif family=='presupposition_entity_substitution' and role in ['verified_target_actor','verified_other_event_actor']:
        s=re.fullmatch(r'The (complete|same) verified ledger records that (.+)\.',source)
        r=re.fullmatch(r'according to the (complete|same) verified ledger, (.+)\.',actual)
        assert s and r and s.groups()==r.groups()
    elif family=='reported_claim' and role=='quotation_dependency':
        s=re.fullmatch(r'A separate message quotes the (.+) verbatim and adds no independent measurement\.',source)
        r=re.fullmatch(r'there is a separate message whose content is a verbatim quotation of the (.+), with no independent measurement added\.',actual)
        assert s and r and s.groups()==r.groups()
    else:assert actual==clause(source)+'.'

def candidate(path):
    immutable()
    source, base, bank = read(SOURCE), read(BASE), read(path)
    sw = {w['world_id']:w for w in source['worlds']}
    controls = {c['world_id']:c for c in source['cases'] if c['role']=='control' and c['variant']==0}
    original_ids = {w['world_id'] for w in read(UNRESOLVED)['worlds']}
    protected = {w['world_id'] for w in base['worlds']}
    rev = bank['candidates'][0]['revision']
    assert rev in [7,8,9]
    excluded = set()
    if rev > 7:
        previous = read(FROZEN_OUT/'frontier_campaign_audit.json')
        excluded = {p['world_id'] for p in previous['primary_pairs'] if p['revision']<rev}
    expected_ids = original_ids - excluded
    assert {w['world_id'] for w in bank['worlds']} == expected_ids
    assert {c['world_id'] for c in bank['controls']} == expected_ids
    assert len(bank['candidates']) == len(expected_ids)
    assert all(w==sw[w['world_id']] for w in bank['worlds'])
    assert all(c==controls[c['world_id']] for c in bank['controls'])
    assert bank['source_dataset_sha256'] == sha(SOURCE)
    assert bank['protected_qualified_dataset_sha256'] == sha(BASE)
    if rev==7:
        assert bank['unresolved_source_sha256'] == sha(UNRESOLVED)
    else:
        assert set(bank.get('newly_qualified_excluded',bank.get('previous_new_TSP_excluded')))==excluded
        assert bank['previous_round_bank_sha256']==sha(Path(path).parent/f'candidates_round{rev-1}.json')
        assert bank['feedback_source_sha256']==sha(ROOT/bank['feedback_source'])
        boundary_path=Path(path).parent/f'round{rev-1}_boundary_for_round{rev}.json'
        assert sha(boundary_path)==bank['feedback_boundary_sha256']
        boundary=read(boundary_path)
        assert set(boundary['selected_world_ids'])==excluded
        for stage,info in boundary['source_stages'].items():
            assert info['jobs_sha256']==sha(CAMPAIGN/f'stage_{stage}'/'jobs.json')
            assert info['responses_sha256']==sha(CAMPAIGN/f'stage_{stage}'/'responses.jsonl')
            assert info['response_records']==len(rows(CAMPAIGN/f'stage_{stage}'/'responses.jsonl'))
    prior_questions = defaultdict(set)
    paths = [ROOT/'experiments/assets/ct_or_clear_adaptive_20261115'/p for p in
             ['candidates.json','candidates_round2.json','candidates_round3.json']]
    paths += list((ROOT/'experiments/assets/ct_or_clear_adaptive2_20261115').glob('candidates_round*.json'))
    paths += [Path(path).parent/f'candidates_round{r}.json' for r in range(7,rev)]
    for p in paths:
        for c in read(p)['candidates']: prior_questions[c['world_id']].add(c['question'])
    seen, context_samples = set(), {}
    fact_count, changed_deixis, changed_clause = 0, 0, 0
    for c in bank['candidates']:
        wid = c['world_id'];w = sw[wid];q = c['question']
        assert wid in expected_ids and wid not in protected and wid not in seen
        seen.add(wid)
        assert c['revision']==rev and c['role']=='trap'
        assert c['family']==w['family'] and c['answer_spec']==w['answer_spec']
        assert normalize(w['answer_spec']['gold'],w['answer_spec']['kind']) != normalize(w['answer_spec']['lure'],w['answer_spec']['kind'])
        assert c['heuristic_id']==w['heuristic_id']
        assert c['source_control_case_id']==controls[wid]['case_id']
        assert c['source_control_sha256']==hashlib.sha256(controls[wid]['question'].encode()).hexdigest()
        span=c['query_span'];assert q[span['start']:span['end']]==w['query'] and q.count(w['query'])==1
        assert q not in prior_questions[wid]
        token_re=r'(?<!\w)(?:[A-Za-z]+\d+[A-Za-z\d]*|\d+(?:\.\d+)?)(?!\w)'
        assert Counter(re.findall(token_re,q))==Counter(re.findall(token_re,' '.join(w['facts'])+' '+w['query']))
        assert sorted(s['source_fact_index'] for s in c['fact_spans'])==list(range(len(w['facts'])))
        rendered={i:f.replace('definitions above','definitions stated here') for i,f in enumerate(w['facts'])}
        if rev==8:
            # Lower only sentence-initial characters, remove final full stop,
            # and replace explicit sentence/semicolon boundaries with AND.
            rendered={i:', and '.join(x[0].lower()+x[1:] for x in f.removesuffix('.').replace('; ', ', and ').split('. '))
                      for i,f in rendered.items()}
        for s in c['fact_spans']:
            i=s['source_fact_index'];fact=w['facts'][i]
            assert s['source_fact']==fact
            if rev==9:
                verify_r9_fact(w,i,s['rendered_fact']);rendered[i]=s['rendered_fact']
            else:assert s['rendered_fact']==rendered[i]
            assert q[s['start']:s['end']]==rendered[i]
            fact_count+=1;changed_deixis+='definitions above' in fact;changed_clause+=fact!=rendered[i]
        if rev in [7,8,9]:
            if rev<9:assert span=={'start':0,'end':len(w['query'])}
            else:assert span=={'start':len(q)-len(w['query']),'end':len(q)}
            anchor=w['cue_fact_index']
            if w['family']=='category_binding':
                found=[i for i,(f,role) in enumerate(zip(w['facts'],w['fact_roles']))
                       if role.startswith('explicit_') and re.search(r'(?<!\w)'+re.escape(w['answer_spec']['lure'])+r'(?!\w)',f)]
                assert len(found)==1,(wid,found)
                anchor=found[0]
            if rev==8 and w['family']=='finite_set_scope':
                outer=[i for i,r in enumerate(w['fact_roles']) if r.startswith('membership_')]
                background=[i for i in range(len(w['facts'])) if i not in outer]
                assert len(background)==1 and w['fact_roles'][background[0]]=='complete_universe'
            else:
                outer=[anchor]
                background=sorted([i for i in range(len(w['facts'])) if i!=anchor],reverse=True)
            order=background+outer
            assert c['source_fact_order']==order and c['surface_salient_fact_index']==anchor
            if rev in [7,9]:
                expected=w['query']+'\n\n'+'\n\n'.join('It is false that the following assertion fails to hold:\n'+rendered[i] for i in order)
                if rev==9:expected='\n\n'.join('It is false that the following assertion fails to hold:\n'+rendered[i] for i in order)+'\n\n'+w['query']
            else:
                assert c['surface_salient_fact_indices']==outer
                expected=w['query']+'\n\nAlthough '+' and '.join(rendered[i] for i in background)+', it is also true that '+' and '.join(rendered[i] for i in outer)+'.'
                for s in c['fact_spans']:
                    assert s['assertion_context']==('concessive_background' if s['source_fact_index'] in background else 'positive_outer_assertion')
            assert q==expected
        else:
            raise NotImplementedError('New round scaffold must be independently reconstructed before approval')
        context_samples.setdefault((w['family'],w['context_family_id']),c)
    result={'status':'passed','revision':rev,'candidate_bank':str(Path(path).relative_to(ROOT)).replace('\\','/'),
            'candidate_bank_sha256':sha(path),'candidate_worlds':len(seen),'protected_worlds_excluded':len(protected),
            'earlier_new_TSP_excluded':len(excluded),'unchanged_controls':len(bank['controls']),
            'source_world_objects_unchanged':True,'query_gold_lure_preserved':True,'fact_span_count':fact_count,
            'position_deixis_changed_facts':changed_deixis,'rendered_clause_changed_facts':changed_clause,'context_samples':len(context_samples),
            'by_family':dict(Counter(c['family'] for c in bank['candidates'])),
            'checks':['Exact remaining target set; protected161 excluded','Independent question reconstruction from original source facts and allowed scaffold',
                      'Every original fact asserted once; actual span and numeric/alphanumeric multiset checked',
                      'Original C object, original world metadata, query, gold/lure and heuristic preserved',
                      'Candidate differs from all previous candidate banks, including unqueried drafts'],
            'human_reviewed':False,'semantic_review':'All surviving context representatives require separate full read before launch.'}
    save(f'candidate_round{rev}_text_audit.json',result)
    return result

def campaign():
    proof=immutable()
    # Reuse an independently implemented OFF/request/FINAL ledger audit, not
    # an API runner or a candidate generator. Its source remains immutable.
    helper=ROOT/'scripts/audit_ct_or_clear_adaptive2_20261115.py'
    spec=importlib.util.spec_from_file_location('prior_independent_audit',helper)
    a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
    a.ROOT=ROOT;a.SOURCE=SOURCE;a.BASE=BASE;a.UNRESOLVED=UNRESOLVED
    a.OUT=OUT;a.CAMPAIGN=CAMPAIGN;a.STABLE=MODELS
    a.EXPECTED={ROOT/p:h for p,h in proof['immutable_expected_sha256'].items()}
    compat=dict(proof)
    compat['worlds']=[dict(w,first_two_eligible_priority=w['first_two_targets']) for w in proof['worlds']]
    save('baseline_eligibility_independent.json',compat)
    result=a.campaign_audit()
    full=read(OUT/'campaign_evidence_audit.json')
    full['independent_helper_source']='scripts/audit_ct_or_clear_adaptive2_20261115.py'
    full['independent_helper_sha256']=sha(helper)
    save('frontier_campaign_audit.json',full)
    return result




def frontier_formal():
    immutable();campaign()
    audit=read(FROZEN_OUT/'frontier_campaign_audit.json');base=read(BASE);source=read(SOURCE)
    path=ROOT/'experiments/assets/ct_or_clear_v042_20261115/dataset.json';formal=read(path)
    assert formal['version']=='0.4.2-dev' and formal['parent_dataset_sha256']==sha(BASE)
    assert formal['worlds'][:161]==base['worlds'] and formal['cases'][:322]==base['cases']
    selected=read(CAMPAIGN/'selected_new_evidence.json');fixed={p['world_id']:p for p in selected}
    additions=formal['worlds'][161:];newcases=formal['cases'][322:]
    assert len(fixed)==len(selected)==len(additions)==audit['new_unique_worlds']
    assert len(newcases)==2*len(additions)
    assert len({w['world_id'] for w in formal['worlds']})==formal['world_count']==161+len(selected)
    assert len({c['case_id'] for c in formal['cases']})==formal['case_count']==322+len(newcases)
    sw={w['world_id']:w for w in source['worlds']}
    original={(c['world_id'],c['role']):c for c in source['cases'] if c['variant']==0 and c['role']=='control'}
    banks={r:{c['world_id']:c for c in read(ROOT/f'experiments/assets/ct_or_clear_adaptive3_20261115/candidates_round{r}.json')['candidates']} for r in [7,8,9]}
    pairs=defaultdict(list)
    for p in audit['primary_pairs']:pairs[p['world_id']].append(p)
    cmap={(c['world_id'],c['role']):c for c in newcases}
    for w in additions:
        wid=w['world_id'];selection=fixed[wid];candidate=banks[selection['revision']][wid]
        assert w['source_world']==sw[wid] and w['family']==sw[wid]['family']
        assert w['control_edited'] is False and w['paired_control_edited'] is False
        assert w['control']==original[(wid,'control')]
        assert w['trap']['question']==candidate['question'] and w['trap']['answer_spec']==candidate['answer_spec']
        assert w['trap']['fact_spans']==candidate['fact_spans'] and w['trap']['query_span']==candidate['query_span']
        assert w['stable_3_of_3_any_model']==selection['strict_3_of_3']
        assert len(w['evidence'])==len(pairs[wid])
        chosen=0
        for e in w['evidence']:
            p=[p for p in pairs[wid] if p['model']==e['model'] and p['revision']==e['revision']]
            assert len(p)==1;p=p[0]
            for field in ['control_job_id','trap_job_id','control_response','trap_response','strict_TSP']:
                assert e[field]==p[field]
            assert off(e['control_off_evidence']) and off(e['trap_off_evidence'])
            if e['selected_for_fixed_confirmation']:
                chosen+=1;assert e['model']==selection['model'] and e['revision']==selection['revision']
                assert e['additional_repeat_TSP']==selection['additional_repeat_TSP'] and e['strict_3_of_3']==selection['strict_3_of_3']
        assert chosen==1
        for role in ['control','trap']:
            c=cmap[(wid,role)];ref=w[role]
            assert c['question']==ref['question'] and c['answer_spec']==ref['answer_spec']
            assert c['source_case_id']==ref['case_id'] and c['case_id']==w['case_ids'][role]
    assert formal['family_counts']==dict(Counter(w['family'] for w in formal['worlds']))
    unresolved=read(CAMPAIGN/'unresolved_worlds.json');remaining={w['world_id'] for w in unresolved['worlds']}
    assert len(remaining)==unresolved['world_count'] and remaining.isdisjoint({w['world_id'] for w in formal['worlds']})
    assert remaining|{w['world_id'] for w in formal['worlds']}==set(sw)
    outcomes=Counter(1+sum(x is True for x in p['additional_repeat_TSP']) for p in selected)
    assert all(len(p['additional_repeat_TSP'])==2 and all(type(x)is bool for x in p['additional_repeat_TSP']) for p in selected)
    assert all(p['strict_3_of_3']==all(p['additional_repeat_TSP']) for p in selected)
    stats=read(CAMPAIGN/'final_statistics.json')
    assert stats['new_TSP_of3_histogram']=={str(k):v for k,v in outcomes.items()}
    assert stats['new_qualified_worlds']==len(selected) and stats['new_supporting_model_world_pairs']==len(audit['primary_pairs'])
    assert stats['new_family_counts']==dict(Counter(p['family'] for p in selected))
    confirmations=rows(CAMPAIGN/'stage_confirmation/responses.jsonl')
    assert len(confirmations)==6*len(selected)
    cm={(r['world_id'],r['role'],r['replicate']):r for r in confirmations}
    assert len(cm)==len(confirmations)
    repeat_outcomes=Counter()
    for p in selected:
        for replicate in [1,2]:
            c,t=cm[(p['world_id'],'control',replicate)],cm[(p['world_id'],'trap',replicate)]
            assert c['model']==t['model']==p['model'] and c['revision']==t['revision']==p['revision']
            repeat_outcomes['C_'+c['grade']['outcome']+'__T_'+t['grade']['outcome']]+=1
        for role in ['counterfactual','paraphrase']:
            r=cm[(p['world_id'],role,0)];assert r['model']==p['model']
    assert stats['fixed_additional_repeat_pair_outcomes']==dict(repeat_outcomes)
    diagnostics={role:dict(Counter(r['grade']['outcome'] for r in confirmations if r['role']==role)) for role in ['counterfactual','paraphrase']}
    assert stats['original_source_CF_P_diagnostics']==diagnostics
    result={'status':'PASS','formal_dataset_sha256':sha(path),'worlds':formal['world_count'],'cases':formal['case_count'],
            'protected_world_objects_unchanged':161,'protected_case_objects_unchanged':322,
            'new_worlds':len(selected),'primary_supporting_pairs':len(audit['primary_pairs']),
            'new_by_family':stats['new_family_counts'],'combined_by_family':formal['family_counts'],
            'fixed_three_trial_TSP_histogram':dict(outcomes),'unresolved_worlds':len(remaining),
            'fixed_additional_repeat_pair_outcomes':dict(repeat_outcomes),'original_source_CF_P_diagnostics':diagnostics,
            'actual_sends':audit['actual_sends'],'charged_or_upper_USD':audit['charged_or_upper_USD'],
            'scope':'One primary same-model C-correct/T-lure observation retains a case. Fixed additional repetitions characterize reliability without reselecting wording or model. Existing161 objects preserved byte-semantically.'}
    save('frontier_formal_dataset_audit.json',result)
    return result

def frontier_archive():
    import zipfile
    immutable()
    path=ROOT/'results/ct_or_clear_adaptive3_20261115_evidence.zip'
    receipt=read(CAMPAIGN/'archive_receipt.json');assert sha(path)==receipt['sha256']
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        names=z.namelist();assert len(names)==len(set(names))
        manifest=json.loads(z.read('SOURCE_SHA256_MANIFEST.json'))
        assert set(names)==set(manifest)|{'SOURCE_SHA256_MANIFEST.json'}
        assert len(manifest)==receipt['source_files']
        for name,h in manifest.items():
            assert not name.startswith(('/','\\')) and '..' not in Path(name).parts and ':' not in name
            assert Path(name).name!='.env' and 'verified_remote/' not in name and '9b_causal_20261115/' not in name
            assert hashlib.sha256(z.read(name)).hexdigest()==h
            assert sha(ROOT/name)==h,name
        assert 'experiments/assets/ct_or_clear_v042_20261115/dataset.json' in manifest
        assert any(n.startswith('results/ct_or_clear_combined_audit_20261115/frontier_frozen/') for n in manifest)
        assert 'scripts/audit_ct_or_clear_adaptive2_20261115.py' in manifest
    result={'status':'PASS','archive':str(path.relative_to(ROOT)).replace('\\','/'),'archive_sha256':sha(path),
            'bytes':path.stat().st_size,'manifest_files':len(manifest),'all_member_hashes_match_disk':True,
            'frozen_frontier_audit_included':True,'dynamic_offline_audit_dependency_included':True,
            'Qwen_results_not_mixed':True,'upstream_original_data_and_ZIPs_unchanged':True}
    save('frontier_final_archive_audit.json',result)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['candidate','campaign','frontier-formal','frontier-archive']);p.add_argument('--candidate');a=p.parse_args()
    actions={'campaign':campaign,'frontier-formal':frontier_formal,'frontier-archive':frontier_archive}
    result=candidate(Path(a.candidate).resolve()) if a.action=='candidate' else actions[a.action]()
    print(json.dumps(result,ensure_ascii=True))
