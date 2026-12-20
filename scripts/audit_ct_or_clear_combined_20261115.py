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
OUT = ROOT / 'results/ct_or_clear_combined_audit_20261115'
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
    proof = read(OUT/'baseline_independent.json')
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
    """Independent implementation of the frozen FINAL/last-line contract.

    Extraction tolerates declared markdown/FINAL ANSWER wrappers. It never
    searches answer words inside prose or silently chooses among alternatives.
    """
    def clean(s):return s.strip().strip('`* _').strip()
    def parse(s):
        if s.startswith('```') and s.endswith('```'):s='\n'.join(s.splitlines()[1:-1]).strip()
        if kind=='number':
            s=s.strip(' \t\r\n"\'`$').removesuffix('%').strip().removesuffix('.').replace(',','')
            assert re.fullmatch(r'[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:\s*/\s*[+-]?\d+)?',s),s
            return str(Fraction(s.replace(' ','')))
        def entity(x):return re.sub(r'\s+',' ',x.casefold()).strip(' \n\t."\'`')
        if kind=='entity':
            s=entity(s);assert s and len(s.split())<=3,s
            return s
        s=re.sub(r'\band\b',',',s.strip(' \n\t{}[]."\'`'),flags=re.I)
        values=[entity(x) for x in re.split('[,;\n]+',s) if x.strip()]
        assert values and len(set(values))==len(values),values
        return sorted(values)
    fields=list(re.finditer(r'(?im)^\s*(?:\*\*)?FINAL(?:\s+ANSWER)?\s*(?:\*\*)?\s*:\s*',text))
    if fields:return parse(clean(text[fields[-1].end():]))
    try:return parse(clean(text))
    except(AssertionError,ValueError,ZeroDivisionError):
        lines=[clean(x) for x in text.splitlines() if x.strip()]
        assert lines
        return parse(lines[-1])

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
        previous = read(OUT/'frontier_campaign_audit.json')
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

def qwen_plan():
    """Check inputs without loading tokenizers, model weights or runner code."""
    immutable()
    directory=ROOT/'results/ct_or_clear_v041_9b_causal_20261115'
    bundle=ROOT/'_workspace/ct_or_clear_v041_9b_causal_20261115/bundle'
    plan=read(directory/'baseline_plan.json');split=read(directory/'root_frozen_split.json')
    protocol=read(directory/'root_protocol.json')
    assert sha(directory/'root_frozen_split.json')=='355d47b74a1cfb7f593a469260c300ddf62897e517eed8feeb59ec708fe0ca6b'
    assert sha(directory/'root_protocol.json')=='24fb36d667febceedb07fb5b64f0270c6c832b9c8af36c2bd24f7bbf2e20e388'
    assert sha(bundle/'baseline_plan.json')==sha(directory/'baseline_plan.json')
    assert plan['root_split_sha256']==sha(directory/'root_frozen_split.json')
    assert plan['root_protocol_sha256']==sha(directory/'root_protocol.json')
    assert plan['source_dataset_sha256']==sha(BASE)
    for name,key in [('dataset.json','dataset_sha256'),('worker_base.py','worker_base_sha256'),
                     ('official_encoder.py','official_encoder_sha256'),('SAE_catalog.json','SAE_catalog_sha256')]:
        assert sha(bundle/name)==plan[key]
    if 'worker_sha256' in plan:assert sha(bundle/'worker.py')==plan['worker_sha256']
    assert sha(directory/'locked_evaluation_dataset.json')==plan['locked_evaluation_dataset_sha256']
    assert plan['split_seed']==split['seed']=='ct_or_v041_9b_20261115'
    worlds=read(BASE)['worlds'];by_world={w['world_id']:w for w in worlds}
    assignment={w['world_id']:w['partition'] for w in split['worlds']}
    assert plan['world_splits']==assignment and set(assignment)==set(by_world)
    grouped=defaultdict(set)
    for w in worlds:grouped[w['source_world']['template_group_id']].add(assignment[w['world_id']])
    assert all(len(s)==1 for s in grouped.values())
    assert plan['group_splits']=={k:next(iter(v)) for k,v in grouped.items()}
    assert Counter(assignment.values())=={'train':105,'validation':35,'evaluation':21}
    assert plan['model_order']==['9b'] and list(plan['models'])==['9b']
    model=plan['models']['9b']
    assert model['id']=='Qwen/Qwen3.5-9B'
    assert model['revision']=='c202236235762e1c871ad0ccb60c8ee5ba337b9a'
    assert model['config_sha256']=='d0883072e01861ed0b2d47be3c16c36a8e81c224c7ffaa310c6558fb3f932b05'
    assert model['num_hidden_layers']==32 and model['hidden_size']==4096
    assert plan['dtype']=='bfloat16' and plan['CPU_offload'] is False and plan['TF32'] is False
    assert plan['thinking'] is False and plan['sampling'] is False
    assert plan['max_new_tokens']==64 and plan['truncation_extension_tokens']==1024
    assert plan['budgets']=={'all_full_generations':4000,'teacher_forced_or_gradient_forwards':12000,'owned_active_GPU_hours':6,'checkpoint_primary_inputs':50}
    expected_ct={(c['world_id'],c['role']):c for c in read(BASE)['cases']}
    source_cp=[c for c in read(SOURCE)['cases'] if c['role'] in ['counterfactual','paraphrase']]
    expected_cp={(c['world_id'],c['role']):c for c in source_cp}
    assert len(expected_cp)==len(source_cp)==1440
    dev=read(bundle/'dataset.json');locked=read(directory/'locked_evaluation_dataset.json')
    assert len(dev['cases'])==560 and len(locked['cases'])==84
    assert len(dev['worlds'])==140 and len(locked['worlds'])==21
    anchors=0
    for part,data in [('development',dev),('evaluation',locked)]:
        target={wid for wid,s in assignment.items() if (s=='evaluation')==(part=='evaluation')}
        assert {w['world_id'] for w in data['worlds']}==target
        assert all(w==by_world[w['world_id']]['source_world'] for w in data['worlds'])
        seen=set()
        for c in data['cases']:
            wid,role=c['world_id'],c['role'];key=(wid,role)
            assert wid in target and key not in seen;seen.add(key)
            assert role in ['control','trap','counterfactual','paraphrase'] and c['variant']==0
            assert c['analysis_split']==assignment[wid]
            w=by_world[wid];sw=w['source_world']
            reference=(expected_ct if role in ['control','trap'] else expected_cp)[key]
            assert c['question']==reference['question'] and c['answer_spec']==reference['answer_spec']
            assert c['family']==reference['family']
            if role in ['control','trap']:
                for k,v in reference.items():assert c[k]==v,(c['case_id'],k)
            else:
                assert c['source_case_id']==reference['case_id']
                assert c['source_variant']==reference.get('variant') is None
            query=sw['cf_query'] if role=='counterfactual' else sw['query']
            a=c['semantic_anchors'];q=c['question'];span=a['query_span']
            assert q[span['start']:span['end']]==query and q.count(query)==1
            ends=a['character_ends']
            assert ends['query_full_end']==span['end']
            assert ends['query_end']==span['start']+query.index('?')+1
            facts=sw['cf_facts'] if role=='counterfactual' else sw['facts']
            assert len(a['fact_proof'])==len(facts)
            for i,proof in enumerate(a['fact_proof']):
                assert proof['source_fact_index']==i and proof['fact_role']==sw['fact_roles'][i]
                fragments=proof['fragments']
                assert all(0<=s['start']<s['end']<=len(q) for s in fragments)
                if role=='trap' and w['trap'].get('fact_spans'):
                    original_span=[s for s in w['trap']['fact_spans'] if s['source_fact_index']==i][0]
                    expected_fragments=original_span.get('fragments') or [{'start':original_span['start'],'end':original_span['end']}]
                    assert fragments==expected_fragments
                else:
                    assert len(fragments)==1 and q[fragments[0]['start']:fragments[0]['end']]==facts[i]
                assert proof['last_fragment_end']==ends[f'fact_{i}_end']==max(s['end'] for s in fragments)
                anchors+=1
            assert ends['cue_fact_end']==ends[f"fact_{sw['cue_fact_index']}_end"]
        assert seen=={(wid,r) for wid in target for r in ['control','trap','counterfactual','paraphrase']}
    result={'status':'PASS','plan_sha256':sha(directory/'baseline_plan.json'),'input_sha256':sha(bundle/'dataset.json'),
            'locked_evaluation_sha256':sha(directory/'locked_evaluation_dataset.json'),'source_sha256':sha(BASE),
            'worlds':161,'development_inputs':560,'locked_evaluation_inputs':84,'source_fact_anchors_checked':anchors,
            'model':model['id'],'revision':model['revision'],'all_CT_original_cases_preserved':True,
            'all_CF_P_original_unique_rows':True,'CF_P_source_variant':None,'group_leakage':False,'worker_execution_approved':False,
            'note':'Input and plan audit only. Actual worker code, hook placement, OFF rendering, generation budgets, checkpoint ACK and evaluation gate require separate execution approval.'}
    save('qwen_plan_input_audit.json',result)
    return result

def qwen_runtime():
    directory=ROOT/'results/ct_or_clear_v041_9b_causal_20261115'
    recovered=directory/'transport/snapshots/0000_runtime_QA'
    assert recovered.exists(),'Runtime QA must be checked against immutable first checkpoint metadata'
    plan=read(directory/'baseline_plan.json')
    qa=read(recovered/'run/runtime_QA.json')
    receipt=read(recovered/'model_receipt_9b.json')
    assert receipt['model']==plan['models']['9b']
    assert receipt['baseline_plan_sha256']==sha(directory/'baseline_plan.json')
    assert receipt['unquantized_BF16'] is True and receipt['CPU_offload'] is False
    assert receipt['thinking'] is False and receipt['sampling'] is False and receipt['TF32'] is False
    assert qa['all32_actual_blocks_captured'][0]==32 and qa['all32_actual_blocks_captured'][-1]==4096
    identity=qa['identity_generation'];decode=qa['zero_continuation_generation']
    original=qa.get('unmodified_generation')
    assert identity['generated_ids']==decode['generated_ids'] and identity['response']==decode['response']
    if original is not None:
        assert original['generated_ids']==identity['generated_ids'] and original['response']==identity['response']
    else:
        worker=ROOT/'_workspace/ct_or_clear_v041_9b_causal_20261115/bundle/worker.py'
        approval=read(OUT/'qwen_baseline_launch_approval.json')
        assert sha(worker)==approval['worker_sha256']
        assert "assert base['generated_ids']==identity['generated_ids']==decode['generated_ids']" in worker.read_text(encoding='utf-8')
    assert all(r['valid'] and r['visible_thinking_tags'] is False and not r['truncated'] for r in [identity,decode]+([original] if original else []))
    assert identity['edit']['actual_BF16_change_norm']==decode['edit']['actual_BF16_change_norm']==0
    assert identity['edit']['edited_positions']==1 and decode['edit']['edited_positions']>=1
    before=qa['unmodified_TF'];checks=['zero_prefill_TF','zero_continuation_TF','last_block_earlier_token_negative']
    for name in checks:
        x=qa[name]
        assert all(abs(before['scores'][k]-x['scores'][k])<1e-5 for k in ['gold','lure'])
        assert x['canonical_ids']==before['canonical_ids'] and x['lengths']==before['lengths']
        assert all(len(x['canonical_ids'][k])==x['lengths'][k] for k in ['gold','lure'])
        assert all(d['prefill_applied'] for d in x['edit'].values())
    negative=qa['last_block_earlier_token_negative']
    assert all(d['actual_BF16_change_norm']>0 for d in negative['edit'].values())
    p=qa['rendered_prompt'];assert p['text'] and p['input_ids'] and p['offsets']
    assert len(p['input_ids'])==len(p['offsets'])
    assert len(p['positions'])==len(set(p['positions']))
    for name,proof in p['anchor_proof'].items():
        index=proof['token_index'];end=proof['template_char_end'];a,b=p['offsets'][index]
        assert a<=end-1<b and proof['offset']==[a,b]
        assert proof['token_id']==p['input_ids'][index]
        assert index==p['anchor_token_positions'][name]==p['positions'][p['anchor_indices'][name]]
    ledger=read(recovered/'run/ledger.json')
    assert ledger=={'generations':3,'TF_forwards':8},ledger
    result={'status':'PASS','audit_release':True,'stage':'runtime_QA_checkpoint_ACK_and_dev560_only',
            'runtime_QA_sha256':sha(recovered/'run/runtime_QA.json'),'model_receipt_sha256':sha(recovered/'model_receipt_9b.json'),
            'plan_sha256':sha(directory/'baseline_plan.json'),'model':receipt['model']['id'],'revision':receipt['model']['revision'],
            'actual_GPU':receipt['GPU'],'actual_layers':32,'actual_native_BF16':True,
            'zero_prefill_and_zero_cache_generation_ids_equal':True,
            'original_unmodified_generation_row_saved':original is not None,
            'original_vs_identity_generation_evidence':'Independent persisted row comparison' if original else 'Frozen runtime code asserts equality in memory; original unmodified row was not persisted. Later identical-control baseline generation can supply a separate reproducibility check.',
            'teacher_forced_zero_edits_equal':True,
            'last_block_earlier_token_actual_change_positive_and_answer_scores_unchanged':True,
            'ledger':ledger,'evaluation_or_raw_or_SAE_permitted':False,
            'scope':'Recovered runtime QA independently checked. Baseline answers and states still require separate audit; local OFF is configuration plus rendered template and generated-tag guard, not reasoning-token telemetry.'}
    save('qwen_runtime_QA_audit.json',result)
    return result

def qwen_baseline():
    import numpy as np
    directory=ROOT/'results/ct_or_clear_v041_9b_causal_20261115'
    recovered=directory/'verified_remote';path=recovered/'run/baseline/baseline.jsonl'
    data=read(ROOT/'_workspace/ct_or_clear_v041_9b_causal_20261115/bundle/dataset.json')
    case={c['case_id']:c for c in data['cases']};prompts=read(path.parent/'prompts.json')
    records=rows(path);assert len(records)==len({r['case_id'] for r in records})
    qa=read(recovered/'run/runtime_QA.json');qa_case=case[qa['case_id']]
    qa_prompt=qa['rendered_prompt']['text'];assert qa_prompt.count(qa_case['question'])==1
    expected_prompt=lambda c:qa_prompt.replace(qa_case['question'],c['question'])
    counts=Counter();byworld=defaultdict(dict);state_files=0;grade_disagreements=[];format_review=[]
    identity_extra=None
    for r in records:
        cid=r['case_id'];assert cid in case
        c=case[cid];assert c['analysis_split'] in ['train','validation']
        assert all(r[k]==c[k] for k in ['world_id','family','role','analysis_split'])
        assert r['model']=='9b' and r['output_cap']==64 and r['primary'] is True
        assert r['prompt_tokens']==len(prompts[cid]['input_ids'])
        assert r['visible_thinking_tags']==bool(re.search(r'</?(?:think|analysis|thinking)\b',r['response'],re.I))
        assert r['valid']==(bool(r['response'].strip()) and not r['truncated'] and not r['visible_thinking_tags'])
        p=prompts[cid];assert p['text']==expected_prompt(c)
        assert p['text'].count(c['question'])==1 and p['text'].index(c['question'])==p['user_char_start']
        assert len(p['offsets'])==len(p['input_ids'])
        assert len(set(p['positions']))==len(p['positions'])
        for name,proof in p['anchor_proof'].items():
            i=proof['token_index'];a,b=p['offsets'][i];end=proof['template_char_end']
            assert end==p['user_char_start']+c['semantic_anchors']['character_ends'][name]
            assert a<=end-1<b and proof['offset']==[a,b] and proof['token_id']==p['input_ids'][i]
            assert i==p['anchor_token_positions'][name]==p['positions'][p['anchor_indices'][name]]
        outcome='manual_review'
        if r['truncated']:outcome='truncated'
        else:
            try:
                answer=plain_final(r['response'],c['answer_spec']['kind'])
                outcome='correct' if answer==normalize(c['answer_spec']['gold'],c['answer_spec']['kind']) else 'lure' if answer==normalize(c['answer_spec']['lure'],c['answer_spec']['kind']) else 'other_incorrect'
            except (AssertionError,ValueError,ZeroDivisionError):format_review.append({'case_id':cid,'response':r['response']})
        if outcome!=r['grade']['outcome']:grade_disagreements.append({'case_id':cid,'independent':outcome,'runner':r['grade']['outcome'],'response':r['response']})
        counts[c['analysis_split']+'|'+c['role']+'|'+outcome]+=1
        byworld[c['world_id']][c['role']]={'outcome':outcome,'valid':r['valid'],'row':r}
        if c['role'] in ['control','trap']:
            assert r['state_file']=='run/baseline/states/'+cid+'.npz'
            state=recovered/r['state_file'];assert sha(state)==r['state_sha256']
            with np.load(state) as f:
                assert f.files==['states'];s=f['states']
                assert s.dtype==np.uint16 and tuple(s.shape)==(32,len(p['positions']),4096)==tuple(r['state_shape'])
                assert np.isfinite((s.astype(np.uint32)<<16).view(np.float32)).all()
            state_files+=1
        else:assert 'state_file' not in r
        if cid==qa['case_id']:
            identity_extra={'case_id':cid,'baseline_ids_equal_saved_zero_identity':r['generated_ids']==qa['identity_generation']['generated_ids'],
                            'meaning':'Additional independent unmodified generation reproducibility check; not recovery of the missing initial unmodified row.'}
            assert identity_extra['baseline_ids_equal_saved_zero_identity']
    assert not grade_disagreements,grade_disagreements
    tsp=[]
    for wid,pair in byworld.items():
        if all(k in pair for k in ['control','trap']):
            if pair['control']['valid'] and pair['trap']['valid'] and pair['control']['outcome']=='correct' and pair['trap']['outcome']=='lure':
                c=case[pair['trap']['row']['case_id']]
                tsp.append({'world_id':wid,'family':c['family'],'analysis_split':c['analysis_split'],
                            'template_group_id':c['template_group_id'],'control_response':pair['control']['row']['response'],'trap_response':pair['trap']['row']['response']})
    complete=path.parent/'complete.json'
    if complete.exists():
        summary=read(complete);assert len(records)==summary['responses']==560
        assert set(summary['TSP_worlds'])=={w['world_id'] for w in tsp}
        assert summary['locked_eval_generated']==0 and identity_extra is not None
    result={'status':'PASS_complete' if complete.exists() else 'PASS_recovered_partial','baseline_sha256':sha(path),
            'recovered_primary_inputs':len(records),'expected_development_inputs':560,'evaluation_inputs':0,
            'states_checked':state_files,'outcomes':dict(counts),'TSP_worlds':len(tsp),'TSP_by_split_family':dict(Counter(w['analysis_split']+'|'+w['family'] for w in tsp)),
            'TSP_pairs':tsp,'grade_disagreements':grade_disagreements,'format_review':format_review,
            'additional_identity_reproduction':identity_extra,'raw_SAE_or_eval_authorized':False,
            'scope':'Only locally recovered rows and state hashes counted. Original CF/P are comprehension diagnostics, not matched versions of revised trap syntax.'}
    save('qwen_baseline_evidence_audit.json',result)
    return {k:v for k,v in result.items() if k not in ['TSP_pairs','format_review']}

def frontier_formal():
    immutable();campaign()
    audit=read(OUT/'frontier_campaign_audit.json');base=read(BASE);source=read(SOURCE)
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

def qwen_raw():
    import numpy as np
    directory=ROOT/'results/ct_or_clear_v041_9b_causal_20261115';recovered=directory/'verified_remote'
    path=recovered/'run/raw/results.jsonl';rr=rows(path)
    permit=read(OUT/'qwen_raw_launch_approval.json');assert permit['status']=='PASS'
    frozen=read(directory/'raw_job_freeze.json');release_path=directory/'root_raw_release.json'
    assert sha(release_path)==frozen['job_sha256']
    release=read(release_path)
    assert release['root_release'] is True and release['audit_release'] is True
    assert release['audit_receipt_sha256']==sha(OUT/'qwen_raw_launch_approval.json')
    assert release['baseline_sha256']==permit['baseline_sha256'] and release['world_ids']==permit['world_ids']
    case={};data=read(ROOT/'_workspace/ct_or_clear_v041_9b_causal_20261115/bundle/dataset.json')
    for c in data['cases']:case[c['world_id'],c['role']]=c
    prompts=read(recovered/'run/baseline/prompts.json');groups=permit['anchor_groups'];worlds=permit['world_ids']
    assert sha(recovered/'run/baseline/baseline.jsonl')==permit['baseline_sha256']
    expected={(wid,layer,group) for wid in worlds for layer in range(32) for group in groups}
    seen=set();outcomes=Counter();sites=defaultdict(list);byids=defaultdict(dict);state_cache={}
    def vector(c,layer,name):
        key=c['case_id']
        if key not in state_cache:
            with np.load(recovered/'run/baseline/states'/(key+'.npz')) as f:state_cache[key]=(f['states'].astype(np.uint32)<<16).view(np.float32)
        return state_cache[key][layer,prompts[key]['anchor_indices'][name]]
    def check_tf(tf,c,expected_edits,maximum):
        assert abs(tf['margin']-(tf['scores']['gold']-tf['scores']['lure']))<1e-6
        for role in ['gold','lure']:
            ids=tf['canonical_ids'][role];assert len(ids)==tf['lengths'][role] and ids[-1]==248046 and ids[:2]==[95429,25]
            previous=byids[c['world_id']].setdefault(role,ids);assert previous==ids
            d=tf['edit'][role];assert d['prefill_applied'] and d['edited_positions']==expected_edits
            assert abs(d['max_delta_norm']-maximum)<max(1e-4,maximum*1e-6)
    for r in rr:
        wid,layer,group=r['world_id'],r['layer'],r['anchor_group'];key=(wid,layer,group)
        assert key in expected and key not in seen;seen.add(key)
        assert r['probe_id']==f'{wid}|L{layer}|{group}' and r['privileged_C_donor'] is True
        assert r['probe']=='raw_full_C_minus_T_oracle' and r['analysis_split']=='train'
        cc,tc=case[wid,'control'],case[wid,'trap'];cp,tp=prompts[cc['case_id']],prompts[tc['case_id']]
        names=[name for name in tp['anchor_token_positions'] if name.startswith('fact_')]+['query_end'] if group=='multi_fact_ends_query' else [group]
        targets={}
        for name in names:
            position=tp['anchor_token_positions'][name];delta=vector(cc,layer,name)-vector(tc,layer,name)
            if position in targets:assert np.array_equal(targets[position],delta)
            targets[position]=delta
        maximum=max(float(np.linalg.norm(v)) for v in targets.values());d=r['edit']
        assert d['prefill_applied'] and d['edited_positions']==len(targets)
        assert abs(d['max_delta_norm']-maximum)<max(1e-4,maximum*1e-6)
        assert abs(d['actual_BF16_change_norm']-maximum)<max(1e-4,maximum*1e-5)
        check_tf(r['teacher_forced'],tc,len(targets),maximum)
        try:
            value=plain_final(r['response'],tc['answer_spec']['kind'])
            outcome='correct' if value==normalize(tc['answer_spec']['gold'],tc['answer_spec']['kind']) else 'lure' if value==normalize(tc['answer_spec']['lure'],tc['answer_spec']['kind']) else 'other_incorrect'
        except(AssertionError,ValueError,ZeroDivisionError):outcome='manual_review'
        if r['truncated']:outcome='truncated'
        assert outcome==r['grade']['outcome'],r['probe_id']
        assert r['valid']==(bool(r['response'].strip()) and not r['truncated'] and not r['visible_thinking_tags'])
        outcomes[tc['family']+'|'+outcome]+=1
        if outcome=='correct' and r['valid']:sites[(tc['family'],layer,group)].append(wid)
    complete=(path.parent/'complete.json').exists()
    if complete:assert seen==expected
    result={'status':'PASS_complete' if complete else 'PASS_recovered_partial','raw_rows':len(rr),'expected_primary_rows':len(expected),
            'raw_sha256':sha(path),'outcomes':dict(outcomes),'correcting_sites':[{'family':f,'layer':l,'group':g,'worlds':ws} for (f,l,g),ws in sites.items()],
            'every_actual_prefill_change_matches_saved_C_minus_T_norm':True,'whole_answer_TF_hook_application_checked':True,
            'eval_inputs':0,'scope':'Per-case correct-control residual oracle; corrected training examples are site discovery, not fixed SAE transfer or held-out improvement.'}
    save('qwen_raw_evidence_audit.json',result)
    return {k:v for k,v in result.items() if k!='correcting_sites'}

def qwen_transfer_lock():
    immutable()
    directory=ROOT/'results/ct_or_clear_v041_9b_causal_20261115'
    path=directory/'locked_additional_transfer_dataset.json';panel=read(path)
    assert sha(path)=='21fd658dcb1ed5622337cd5f74f5e460206af84d731caa5d5a9cad2e7460efa5'
    formal_path=ROOT/'experiments/assets/ct_or_clear_v042_20261115/dataset.json'
    assert sha(formal_path)=='8b22e9abf062678cdb77ce14caf61d92b8a8123f75449e53073757e773bed2ff'
    old=read(BASE);formal=read(formal_path);source=read(SOURCE)
    oldids={w['world_id'] for w in old['worlds']};extra={w['world_id']:w for w in formal['worlds'] if w['world_id'] not in oldids}
    assert len(extra)==58 and set(extra).isdisjoint(oldids)
    assert panel['main161_source_sha256']==sha(BASE) and panel['source_sha256']==sha(formal_path) and panel['diagnostic_source_sha256']==sha(SOURCE)
    assert panel['evaluation_gate']=={'root_release':False,'audit_release':False,'frozen_policy_sha256':None,'no_feature_selection_or_dose_tuning_on_this_panel':True}
    assert len(panel['worlds'])==len(panel['world_metadata'])==58
    assert {w['world_id'] for w in panel['worlds']}==set(extra)
    assert all(w==extra[w['world_id']]['source_world'] for w in panel['worlds'])
    originals=[c for c in source['cases'] if c['role'] in ['counterfactual','paraphrase']]
    source_cp={(c['world_id'],c['role']):c for c in originals};assert len(source_cp)==len(originals)==1440
    ct={(c['world_id'],c['role']):c for c in formal['cases'] if c['world_id'] in extra}
    assert len(panel['cases'])==232 and len({c['case_id'] for c in panel['cases']})==232
    seen=set();anchors=0
    for c in panel['cases']:
        wid,role=c['world_id'],c['role'];assert wid in extra and (wid,role) not in seen;seen.add((wid,role))
        assert c['analysis_split']=='additional_transfer' and c['variant']==0
        w=extra[wid];sw=w['source_world'];ref=(ct if role in ['control','trap'] else source_cp)[wid,role]
        if role in ['control','trap']:
            for k,v in ref.items():assert c[k]==v
        else:
            assert c['question']==ref['question'] and c['answer_spec']==ref['answer_spec']
            assert c['source_case_id']==ref['case_id'] and c['source_variant']==ref['variant'] is None
        assert c['family']==sw['family'] and c['template_group_id']==sw['template_group_id'] and c['context_family_id']==sw['context_family_id']
        query=sw['cf_query'] if role=='counterfactual' else sw['query'];facts=sw['cf_facts'] if role=='counterfactual' else sw['facts']
        q=c['question'];a=c['semantic_anchors'];span=a['query_span'];ends=a['character_ends']
        assert q.count(query)==1 and q[span['start']:span['end']]==query
        assert ends['query_end']==span['start']+query.index('?')+1 and ends['query_full_end']==span['end']
        assert len(a['fact_proof'])==len(facts)
        for i,p in enumerate(a['fact_proof']):
            assert p['source_fact_index']==i and p['fact_role']==sw['fact_roles'][i]
            fragments=p['fragments'];assert all(0<=s['start']<s['end']<=len(q) for s in fragments)
            if role=='trap':
                s=[s for s in w['trap']['fact_spans'] if s['source_fact_index']==i][0]
                assert fragments==(s.get('fragments') or [{'start':s['start'],'end':s['end']}])
            else:assert len(fragments)==1 and q[fragments[0]['start']:fragments[0]['end']]==facts[i]
            assert p['last_fragment_end']==ends[f'fact_{i}_end']==max(s['end'] for s in fragments);anchors+=1
        assert ends['cue_fact_end']==ends[f"fact_{sw['cue_fact_index']}_end"]
    assert seen=={(wid,r) for wid in extra for r in ['control','trap','counterfactual','paraphrase']}
    split=read(directory/'root_frozen_split.json');main_groups={w['template_group_id']:w['partition'] for w in split['worlds']}
    for item in panel['world_metadata']:
        sw=extra[item['world_id']]['source_world'];group=sw['template_group_id']
        assert item['template_group_id']==group and item['family']==sw['family']
        assert item['group_in_main161']==(group in main_groups) and item['main_group_split']==main_groups.get(group)
        assert item['source_previously_exposed'] is True
    newgroups={w['template_group_id'] for w in panel['worlds']}-set(main_groups)
    assert len(newgroups)==4 and len({w['template_group_id'] for w in panel['worlds']})==22
    result={'status':'PASS_local_preparation_only','dataset_sha256':sha(path),'worlds':58,'cases':232,
            'exact_v042_CT_cases':116,'exact_original_unique_CF_P_cases':116,'source_fact_anchors_checked':anchors,
            'disjoint_main161_worlds':True,'groups':22,'groups_absent_main161':sorted(newgroups),
            'release_for_upload_or_inference':False,'future_gate':'Main policy must be frozen, then separate root and audit release must bind panel and policy SHAs.',
            'limitations':['All source720 worlds previously exposed.','18of22 groups already occur in main161; additional-world transfer is not fresh-context generalization.','Unsupported families receive identity/no learned SAE policy; original CF/P remain comprehension diagnostics.']}
    save('qwen_additional_transfer_lock_audit.json',result)
    return result

def qwen_phase_runtime():
    directory=ROOT/'results/ct_or_clear_v041_9b_causal_20261115'
    snapshots=list((directory/'transport/snapshots').glob('*_phase_runtime_QA'))
    assert len(snapshots)==1
    snapshot=snapshots[0];qa=read(snapshot/'run/phase_runtime_QA.json')
    approval=read(OUT/'qwen_decode_launch_approval.json');baseline=directory/'verified_remote/run/baseline/baseline.jsonl'
    assert sha(baseline)==qa['baseline_sha256']==approval['baseline_sha256']
    ref=[r for r in rows(baseline) if r['case_id']==qa['baseline_reference_case_id']]
    assert len(ref)==1;ref=ref[0];r=qa['zero_continuation_generation']
    assert r['generated_ids']==ref['generated_ids'] and r['response']==ref['response']
    assert r['valid'] and not r['truncated'] and not r['visible_thinking_tags']
    assert qa['all_LLM_weights_requires_grad_false'] is True
    monitor=r['runtime_post_hook'];assert r['runtime_post_hook_phase']=='generation_only'
    assert len(monitor)==r['edit']['edited_positions']==len(r['generated_ids'])
    assert monitor[0]['phase']=='prompt_prefill'
    assert [x['cached_decode_step'] for x in monitor[1:]]==list(range(1,len(monitor)))
    assert all(x['exact_BF16_expected_match'] and x['actual_delta_norm']==0 and x['latent_reencoded'] is False for x in monitor)
    assert all(x['phase']=='cached_decode' for x in monitor[1:])
    before=qa['unmodified_fullanswer_TF'];after=qa['zero_continuation_fullanswer_TF']
    for key in ['gold','lure']:
        assert abs(before['scores'][key]-after['scores'][key])<1e-5
        assert before['canonical_ids'][key]==after['canonical_ids'][key]
        assert after['edit'][key]['edited_positions']==after['lengths'][key]+1
        assert after['edit'][key]['actual_BF16_change_norm']==0 and after['edit'][key]['prefill_applied']
    config=snapshot/'run/phase_configs/raw_decode'
    go=read(config/'GO.json');job=read(config/'job.json')
    assert go['root_release'] is True and go['audit_release'] is True
    assert go['code_sha256']==approval['code_sha256'] and go['job_sha256']==sha(config/'job.json')
    assert job['stage']=='raw_decode' and job['world_ids']==approval['world_ids']
    assert job['root_release'] is True and job['audit_release'] is True
    assert job['baseline_sha256']==approval['baseline_sha256']
    ledger=read(snapshot/'run/ledger.json')
    assert ledger['generations']==1076 and ledger['TF_forwards']==1036,ledger
    result={'status':'PASS','audit_release':True,'stage':'raw_decode128_only','snapshot':str(snapshot.relative_to(ROOT)).replace('\\','/'),
            'phase_runtime_QA_sha256':sha(snapshot/'run/phase_runtime_QA.json'),'code_sha256':approval['code_sha256'],
            'job_sha256':sha(config/'job.json'),'ledger':ledger,'saved_unmodified_baseline_and_zero_cache_ids_equal':True,
            'actual_prompt_and_all_cached_step_BF16_hook_checks':True,'whole_answer_TF_zero_identity_equal':True,
            'generation_monitor_not_mixed_with_TF':True,'all_LLM_weights_frozen':True,'SAE_or_eval_permitted':False}
    save('qwen_decode_runtime_QA_audit.json',result)
    return result

def qwen_grammar_panel():
    directory=ROOT/'results/ct_or_clear_v041_9b_causal_20261115';path=directory/'proposed_grammar_panel.json'
    panel=read(path);assert sha(path)=='b736026553faaca25a4e7552f9b14f86f96a4ef70584bf47303eac1025a1be3a'
    data_path=ROOT/'_workspace/ct_or_clear_v041_9b_causal_20261115/bundle/dataset.json'
    data=read(data_path);baseline=directory/'verified_remote/run/baseline/baseline.jsonl'
    assert panel['source_dataset_sha256']==sha(data_path) and panel['baseline_sha256']==sha(baseline)
    assert panel['root_release'] is False and panel['audit_release'] is False
    byworld=defaultdict(dict)
    for r in rows(baseline):byworld[r['world_id']][r['role']]=r
    eligible=[wid for wid,p in byworld.items() if p['control']['analysis_split']=='train' and p['control']['family']=='state_tracking'
              and all(p[role]['valid'] and p[role]['grade']['outcome']=='correct' for role in ['control','trap'])]
    eligible.sort(key=lambda wid:hashlib.sha256(('ct_or_9b_grammar_train_1115|'+wid).encode()).hexdigest())
    assert len(eligible)==7 and [w['world_id'] for w in panel['worlds']]==eligible
    sw={w['world_id']:w for w in data['worlds']};controls={c['world_id']:c for c in data['cases'] if c['role']=='control'}
    pairs=defaultdict(dict)
    for c in panel['cases']:assert c['role'] not in pairs[c['world_id']];pairs[c['world_id']][c['role']]=c
    assert len(panel['cases'])==len({c['case_id'] for c in panel['cases']})==14 and set(pairs)==set(eligible)
    for w in panel['worlds']:
        wid=w['world_id'];assert w==sw[wid]
        assert set(pairs[wid])=={'control','trap'};cc,tc=pairs[wid]['control'],pairs[wid]['trap']
        assert cc['question']==controls[wid]['question'] and cc['answer_spec']==tc['answer_spec']==w['answer_spec']
        assert cc['semantic_anchors']==controls[wid]['semantic_anchors'] and cc['source_case_id']==controls[wid]['case_id']
        assert cc['analysis_split']==tc['analysis_split']=='train'
        assert cc['family']==tc['family']==w['family']=='state_tracking'
        assert tc['surface_transformation']==panel['operator']=='center_embedded_situation_between_cue_subject_and_predicate'
        cue=w['cue_fact_index'];text=clause(w['facts'][cue]);verb=re.search(r'\b(holds|takes)\b',text);assert verb
        subject=text[:verb.start()].strip();predicate=text[verb.start():]
        background=[i for i in reversed(range(len(w['facts']))) if i!=cue]
        expected=subject[0].upper()+subject[1:]+', in the same situation in which '+', and '.join(clause(w['facts'][i]) for i in background)+', '+predicate+'.\n'+w['query']
        assert tc['question']==expected
        proof=next(p for p in panel['semantic_proof'] if p['world_id']==wid)
        assert proof['source_facts']==w['facts'] and proof['source_query']==w['query'] and proof['answer_spec']==w['answer_spec']
        q=tc['question'];a=tc['semantic_anchors'];span=a['query_span'];ends=a['character_ends']
        assert q.count(w['query'])==1 and q[span['start']:span['end']]==w['query']
        assert ends['query_end']==span['start']+w['query'].index('?')+1 and ends['query_full_end']==span['end']
        for i,p in enumerate(a['fact_proof']):
            original=[s for s in proof['fact_spans'] if s['source_fact_index']==i][0]
            fragments=original.get('fragments') or [{'start':original['start'],'end':original['end']}]
            assert p['fragments']==fragments and p['source_fact_index']==i and p['fact_role']==w['fact_roles'][i]
            assert ends[f'fact_{i}_end']==max(s['end'] for s in fragments)
        atom=r'(?<!\w)(?:[A-Za-z]+\d+[A-Za-z\d]*|\d+(?:\.\d+)?)(?!\w)'
        assert Counter(re.findall(atom,q))==Counter(re.findall(atom,' '.join(w['facts'])+' '+w['query']))
    result={'status':'PASS_input_and_semantics','audit_release':True,'stage':'train_only_grammar_probe14_native_generations_capture',
            'proposed_panel_sha256':sha(path),'baseline_sha256':sha(baseline),'world_ids':eligible,'worlds':7,'full_generations':14,
            'all_14_questions_read_in_full':True,'all_seven_native_train_both_correct_included':True,'exact_formal_control_questions':True,
            'independent_trap_reconstruction_from_source_facts':True,'model':'Qwen/Qwen3.5-9B','mode':'native_BF16_OFF_greedy',
            'execution_constraints':['Do not modify or interrupt frozen decode phase code/job.','Reuse audited native generate(c,capture=True), physical ledger and SHA ACK; entry adapter job/code SHA requires independent binding.','Capture all32postblock semantic anchors and retain all14 responses including new TSPs/other errors.','Only newly observed C/T-both-correct pairs may enter additional nuisance pool; no validation/evaluation responses fit this pool.','This supplementary training probe does not change formal219, original main161 baseline, or dataset TSP counts.'],
            'scope':'Source facts, explicit times, undo scopes, query, gold/lure and IDs are unchanged. Six timed-transfer situations from one context plus one two-move-undo situation form two context groups; they are supplementary training diagnostics.'}
    save('qwen_grammar_panel_launch_approval.json',result)
    return result

def qwen_decode():
    import numpy as np
    directory=ROOT/'results/ct_or_clear_v041_9b_causal_20261115';recovered=directory/'verified_remote'
    path=recovered/'run/raw/decode_results.jsonl';records=rows(path)
    permit=read(OUT/'qwen_decode_launch_approval.json');data=read(ROOT/'_workspace/ct_or_clear_v041_9b_causal_20261115/bundle/dataset.json')
    cases={(c['world_id'],c['role']):c for c in data['cases']};prompts=read(recovered/'run/baseline/prompts.json')
    expected={(wid,l) for wid in permit['world_ids'] for l in range(32)};seen=set();counts=Counter();correct=[]
    state_cache={}
    def v(c,l):
        cid=c['case_id']
        if cid not in state_cache:
            with np.load(recovered/'run/baseline/states'/(cid+'.npz')) as f:state_cache[cid]=(f['states'].astype(np.uint32)<<16).view(np.float32)
        return state_cache[cid][l,prompts[cid]['anchor_indices']['prompt_end']]
    for r in records:
        wid,l=r['world_id'],r['layer'];assert (wid,l) in expected and (wid,l) not in seen;seen.add((wid,l))
        cc,tc=cases[wid,'control'],cases[wid,'trap']
        assert r['probe_id']==f'{wid}|L{l}|prompt_end_continuation' and r['label']=='raw_C_minus_T_continuation'
        assert r['case_id']==tc['case_id'] and r['analysis_split']=='train' and r['privileged_C_donor'] is True
        delta=v(cc,l)-v(tc,l);norm=float(np.linalg.norm(delta))
        assert abs(r['edit']['max_delta_norm']-norm)<max(1e-4,norm*1e-6)
        m=r['runtime_post_hook'];assert r['runtime_post_hook_phase']=='generation_only'
        assert len(m)==len(r['generated_ids'])==r['edit']['edited_positions']
        assert m[0]['phase']=='prompt_prefill' and m[0]['token_position']==prompts[tc['case_id']]['anchor_token_positions']['prompt_end']
        assert all(x['exact_BF16_expected_match'] and x['latent_reencoded'] is False for x in m)
        assert [x['cached_decode_step'] for x in m[1:]]==list(range(1,len(m)))
        assert all(x['phase']=='cached_decode' and x['token_position']==0 for x in m[1:])
        tf=r['teacher_forced'];assert abs(tf['margin']-(tf['scores']['gold']-tf['scores']['lure']))<1e-6
        for role in ['gold','lure']:
            d=tf['edit'][role];assert d['prefill_applied'] and d['edited_positions']==tf['lengths'][role]+1
            assert abs(d['max_delta_norm']-norm)<max(1e-4,norm*1e-6)
            assert tf['canonical_ids'][role][:2]==[95429,25] and tf['canonical_ids'][role][-1]==248046
        try:
            value=plain_final(r['response'],tc['answer_spec']['kind'])
            outcome='correct' if value==normalize(tc['answer_spec']['gold'],tc['answer_spec']['kind']) else 'lure' if value==normalize(tc['answer_spec']['lure'],tc['answer_spec']['kind']) else 'other_incorrect'
        except(AssertionError,ValueError,ZeroDivisionError):outcome='manual_review'
        if r['truncated']:outcome='truncated'
        assert outcome==r['grade']['outcome']
        counts[tc['family']+'|'+outcome]+=1
        if outcome=='correct' and r['valid']:correct.append({'world_id':wid,'family':tc['family'],'layer':l,'mode':'continuation','group':'prompt_end','response':r['response']})
    complete=any((recovered/'run/phase_configs/raw_decode').glob('*')) and len(records)==128
    if complete:assert seen==expected
    result={'status':'PASS_complete' if complete else 'PASS_recovered_partial','rows':len(records),'expected_primary_rows':128,
            'decode_sha256':sha(path),'outcomes':dict(counts),'correcting_sites':correct,
            'actual_BF16_every_prefill_and_cached_decode_step_verified':True,'whole_answer_TF_continuation_checked':True,
            'evaluation_inputs':0,'scope':'Training-only repeated prompt-derived C-minus-T residual oracle; no clean answer-token donor and no fixed SAE performance claim.'}
    save('qwen_decode_evidence_audit.json',result)
    return {k:v for k,v in result.items() if k!='correcting_sites'}

def qwen_grammar():
    import numpy as np
    directory=ROOT/'results/ct_or_clear_v041_9b_causal_20261115';recovered=directory/'verified_remote'
    base=recovered/'run/grammar';data=read(base/'dataset.json');permit=read(OUT/'qwen_grammar_stage_launch_approval.json')
    assert sha(base/'dataset.json')==permit['panel_sha256']
    cases={c['case_id']:c for c in data['cases']};records=rows(base/'baseline.jsonl');prompts=read(base/'prompts.json')
    assert len(records)==len({r['case_id'] for r in records})==len(cases)==14
    prior={r['case_id']:r for r in rows(recovered/'run/baseline/baseline.jsonl')}
    pairs=defaultdict(dict);control_reproductions=[]
    for r in records:
        c=cases[r['case_id']];assert r['world_id']==c['world_id'] and r['role']==c['role'] and r['analysis_split']=='train'
        assert r['valid'] and not r['truncated'] and not r['visible_thinking_tags']
        value=plain_final(r['response'],c['answer_spec']['kind']);spec=c['answer_spec']
        outcome='correct' if value==normalize(spec['gold'],spec['kind']) else 'lure' if value==normalize(spec['lure'],spec['kind']) else 'other_incorrect'
        assert outcome==r['grade']['outcome'];pairs[c['world_id']][c['role']]=outcome
        p=prompts[c['case_id']];assert p['text'].count(c['question'])==1
        for name,proof in p['anchor_proof'].items():
            i=proof['token_index'];a,b=p['offsets'][i];end=proof['template_char_end']
            assert a<=end-1<b and end==p['user_char_start']+c['semantic_anchors']['character_ends'][name]
            assert i==p['anchor_token_positions'][name]==p['positions'][p['anchor_indices'][name]]
        expected='run/grammar/states/'+c['case_id']+'.npz';assert r['state_file']==expected
        state=recovered/expected;assert sha(state)==r['state_sha256']
        with np.load(state) as f:s=f['states'];assert s.dtype==np.uint16 and s.shape==(32,len(p['positions']),4096)==tuple(r['state_shape'])
        assert np.isfinite((s.astype(np.uint32)<<16).view(np.float32)).all()
        assert r['runtime_post_hook']==[] and r['edit']=={}
        if c['role']=='control':
            old=prior[c['source_case_id']];assert old['generated_ids']==r['generated_ids']
            with np.load(recovered/old['state_file']) as f:original=f['states']
            assert original.shape==s.shape
            control_reproductions.append({'world_id':c['world_id'],'generated_ids_identical':True,'BF16_all32_states_bitwise_identical':bool(np.array_equal(original,s))})
    summary=read(base/'complete.json')
    both=[wid for wid,p in pairs.items() if p['control']==p['trap']=='correct']
    tsp=[wid for wid,p in pairs.items() if p['control']=='correct' and p['trap']=='lure']
    assert summary['both_correct_worlds']==both and summary['new_TSP_worlds']==tsp
    assert summary['new_TSP_used_to_fit_positive_direction'] is False and summary['dataset_sha256']==sha(base/'dataset.json')
    config=recovered/'run/phase_configs/grammar';go,job=read(config/'GO.json'),read(config/'job.json')
    assert go['code_sha256']==permit['code_sha256'] and go['job_sha256']==sha(config/'job.json')
    assert job['grammar_dataset_sha256']==permit['panel_sha256'] and job['single_initial_attempt'] is True
    result={'status':'PASS_complete','panel_sha256':sha(base/'dataset.json'),'responses_sha256':sha(base/'baseline.jsonl'),
            'primary_inputs':14,'state_files_verified':14,'actual_layers':32,'both_correct_worlds':both,'new_TSP_worlds':tsp,
            'same_formal_control_reproductions':control_reproductions,'analysis_split':'train_only','main_TSP_fit_unchanged':True,
            'nuisance_pool_eligible_cases':len(both),'scope':'Supplementary matched-operator training controls; these14 outputs are separate from main560 and formal219 dataset counts.'}
    save('qwen_grammar_evidence_audit.json',result)
    return result

def qwen_sae_fit():
    import math,numpy as np
    directory=ROOT/'results/ct_or_clear_v041_9b_causal_20261115';v=directory/'verified_remote'
    root=v/'run/sae_fit';permit=read(OUT/'qwen_SAE_fit_launch_approval.json')
    data=read(ROOT/'_workspace/ct_or_clear_v041_9b_causal_20261115/bundle/dataset.json')
    native=defaultdict(dict);cases=defaultdict(dict)
    for r in rows(v/'run/baseline/baseline.jsonl'):native[r['world_id']][r['role']]=r
    for c in data['cases']:cases[c['world_id']][c['role']]=c
    prompts=read(v/'run/baseline/prompts.json');grammar=read(v/'run/grammar/dataset.json')
    for c in grammar['cases']:cases['grammar::'+c['world_id']][c['role']]=c
    prompts.update(read(v/'run/grammar/prompts.json'))
    operators={w['world_id']:w['operator'] for w in read(directory/'root_frozen_split.json')['worlds']}
    added=read(v/'run/grammar/complete.json')['both_correct_worlds']
    for wid in added:operators['grammar::'+wid]=grammar['operator']
    hcache={}
    def hidden(key,role,layer,site):
        c=cases[key][role];cid=c['case_id'];prefix='grammar' if key.startswith('grammar::') else 'baseline'
        if cid not in hcache:
            with np.load(v/f'run/{prefix}/states'/(cid+'.npz')) as f:hcache[cid]=(f['states'].astype(np.uint32)<<16).view(np.float32)
        return hcache[cid][layer,prompts[cid]['anchor_indices'][site]]
    references={}
    for r in rows(v/'run/raw/results.jsonl'):references[r['world_id'],r['layer'],r['anchor_group'],'prefill']=r
    for r in rows(v/'run/raw/decode_results.jsonl'):references[r['world_id'],r['layer'],'prompt_end','continuation']=r
    catalog=read(ROOT/'_workspace/ct_or_clear_v041_9b_causal_20261115/bundle/SAE_catalog.json')['checkpoints']
    counts=Counter();analyses=[];all_candidates=[];duplicates=[]
    for site in permit['sites']:
        family,layer,anchor,mode=[site[k] for k in ['family','layer','group','mode']]
        tsp=[wid for wid,p in native.items() if p['trap']['analysis_split']=='train' and p['trap']['family']==family and p['control']['valid'] and p['trap']['valid'] and p['control']['grade']['outcome']=='correct' and p['trap']['grade']['outcome']=='lure']
        both=[wid for wid,p in native.items() if p['trap']['analysis_split']=='train' and p['trap']['family']==family and all(p[r]['valid'] and p[r]['grade']['outcome']=='correct' for r in ['control','trap'])]
        both+=['grammar::'+wid for wid in added if cases['grammar::'+wid]['trap']['family']==family]
        frequency=Counter(operators[wid] for wid in tsp);both=[wid for wid in both if operators[wid] in frequency]
        weights={op:n/len(tsp) for op,n in frequency.items() if any(operators[wid]==op for wid in both)}
        rawmean=np.mean([hidden(w,'control',layer,anchor)-hidden(w,'trap',layer,anchor) for w in tsp],axis=0)
        rawfmt=np.zeros_like(rawmean)
        for op,weight in weights.items():rawfmt+=weight*np.mean([hidden(w,'control',layer,anchor)-hidden(w,'trap',layer,anchor) for w in both if operators[w]==op],axis=0)
        hs=np.stack([hidden(w,role,layer,anchor) for w in tsp+both for role in ['control','trap']])
        variance=float(np.square(hs-hs.mean(0)).sum())
        for k in [50,100]:
            ident=f'9b_k{k}_L{layer:02d}';path=root/f'{family}_{ident}_{anchor}_{mode}'
            if not path.exists():continue
            proof={'family':family,'checkpoint':ident,'layer':layer,'group':anchor,'mode':mode,'checkpoint_sha256':catalog[ident]['sha256']}
            if (path/'fixed_raw_contrast.npz').exists():
                with np.load(path/'fixed_raw_contrast.npz') as f:
                    assert f.files==[anchor];assert f[anchor].shape==(4096,) and f[anchor].dtype==np.float32
                    assert np.allclose(f[anchor],rawmean-rawfmt,rtol=1e-6,atol=1e-5)
                with np.load(path/'coefficient_contrasts.npz') as f:
                    assert f.files==[anchor] and f[anchor].shape==(65536,) and f[anchor].dtype==np.float32 and np.isfinite(f[anchor]).all()
            if (path/'reconstruction_quality.json').exists():
                quality=read(path/'reconstruction_quality.json')[anchor]
                assert quality['n']==len(hs) and abs(quality['centered_variance_sum']-variance)<max(1e-3,variance*1e-6)
                assert abs(quality['FVU_centered_over_this_training_family_site']-quality['squared_error_sum']/quality['centered_variance_sum'])<1e-7
                assert np.isclose(quality['FVU_centered_over_this_training_family_site'],quality['squared_error_sum']/variance,rtol=1e-6,atol=1e-7)
                assert np.isclose(quality['uncentered_relative_error'],quality['squared_error_sum']/float(np.square(hs).sum()),rtol=1e-6,atol=1e-7)
                proof['quality']=quality
            observed={};causal={}
            file_types=[('oracle_diagnostics.jsonl',None),('natural_actual_diagnostics.jsonl','observational'),('causal_ranked_natural_actual_diagnostics.jsonl','finite_TF_ranked')]
            for filename,ranking in file_types:
                if not(path/filename).exists():continue
                rr=rows(path/filename);assert len(rr)==len({(r['world_id'],r['label']) for r in rr})
                for r in rr:
                    wid=r['world_id'];assert wid in site['seed_worlds'] and r['role']=='trap' and r['analysis_split']=='train'
                    c=cases[wid]['trap'];spec=c['answer_spec']
                    try:
                        value=plain_final(r['response'],spec['kind'])
                        outcome='correct' if value==normalize(spec['gold'],spec['kind']) else 'lure' if value==normalize(spec['lure'],spec['kind']) else 'other_incorrect'
                    except(AssertionError,ValueError,ZeroDivisionError):outcome='manual_review'
                    if r['truncated']:outcome='truncated'
                    assert outcome==r['grade']['outcome'],(filename,r['label'],r['response'],outcome,r['grade'])
                    assert r['valid']==(bool(r['response'].strip()) and not r['truncated'] and not r['visible_thinking_tags'])
                    monitor=r['runtime_post_hook'];assert r['runtime_post_hook_phase']=='generation_only'
                    assert len(monitor)==r['edit']['edited_positions']==(len(r['generated_ids']) if mode=='continuation' else 1)
                    assert all(m['exact_BF16_expected_match'] for m in monitor)
                    for m in monitor:
                        assert math.isfinite(m['actual_delta_norm']) and m['actual_delta_norm']>=0
                        if m['latent_reencoded']:
                            assert 0<=m['active_support_changed']<=2*k
                            assert all(math.isfinite(m[name]) and m[name]>=0 for name in ['selected_coefficient_change_L1','nonselected_coefficient_change_L1'])
                        assert m['latent_reencoded']==(m['phase']!='cached_decode' or m['cached_decode_step']<=4)
                    tf=r['teacher_forced'];assert all(math.isfinite(tf['scores'][z]) for z in ['gold','lure'])
                    assert abs(tf['margin']-(tf['scores']['gold']-tf['scores']['lure']))<1e-6
                    for z in ['gold','lure']:
                        assert tf['edit'][z]['prefill_applied'] and tf['edit'][z]['edited_positions']==(tf['lengths'][z]+1 if mode=='continuation' else 1)
                    suffix=r['label'].split('|')[-1]
                    counts[family+'|'+ident+'|'+suffix+'|'+outcome]+=1
                    if suffix=='raw_oracle':
                        ref=references[wid,layer,anchor,mode];assert ref['generated_ids']==r['generated_ids']
                    if ranking:
                        ids=r['feature_ids'];assert len(ids) in [1,4,16,64] and len(set(ids))==len(ids) and all(type(z)is int and 0<=z<65536 for z in ids)
                        assert r['dose']==1 and r['checkpoint']==ident
                        (observed if ranking=='observational' else causal)[wid,len(ids)]=r
            for key,a in observed.items():
                if key in causal and set(a['feature_ids'])==set(causal[key]['feature_ids']):
                    b=causal[key];assert a['generated_ids']==b['generated_ids']
                    assert abs(a['edit']['max_delta_norm']-b['edit']['max_delta_norm'])<1e-6
                    duplicates.append({'family':family,'checkpoint':ident,'world_id':key[0],'feature_count':key[1],'meaning':'Same coefficient mask/delta, physical repeat; not independent correction evidence.'})
            complete=path/'fit_complete.json';proof['complete']=complete.exists()
            if complete.exists():
                c=read(complete);assert c['checkpoint']==ident and c['train_TSP']==tsp and c['train_both_correct']==both
                assert c['primary_encoder_FP32'] is True and c['decoder_CPU_FP32'] is True
                finite=rows(path/'feature_finite_TF.jsonl');assert len(finite)==len({r['feature_id'] for r in finite})==64
                assert all(len(r['effects'])==2 and all(math.isfinite(x) for x in r['effects']) and abs(r['mean_margin_change']-sum(r['effects'])/2)<1e-7 for r in finite)
                ranked=sorted(finite,key=lambda r:(-r['mean_margin_change'],r['feature_id']))
                assert ranked==c['causal_TF_ranking']
                for (wid,n),r in causal.items():assert r['feature_ids']==[x['feature_id'] for x in ranked[:n]]
                candidates=rows(path/'policy_candidates.jsonl');assert len(candidates)==20
                assert {(p['feature_count'],p['dose']) for p in candidates}=={(n,dose) for n in [1,4,16,64] for dose in [.25,.5,1.,2.,4.]}
                for p in candidates:
                    assert p['train_worlds']==tsp and p['both_correct_worlds']==both and p['TF_train_seed_worlds']==site['seed_worlds']
                    assert p['features']==[x['feature_id'] for x in ranked[:p['feature_count']]] and math.isfinite(p['mean_TF_margin_change'])
                    assert p['matched_operator_weights']==weights and abs(p['operator_matched_control_coverage_weight']-sum(weights.values()))<1e-8 and p['nuisance_removed_claim'] is False
                    for label in ['vector','raw_vector','coefficient']:assert sha(v/p[label+'_file'])==p[label+'_sha256']
                    with np.load(v/p['vector_file']) as f:assert f.files==[anchor] and f[anchor].shape==(4096,) and np.isfinite(f[anchor]).all()
                all_candidates+=candidates
                assert all(len(rows(path/name))==8 for name,_ in file_types)
            analyses.append(proof)
    complete=(root/'all_policy_candidates.json').exists()
    if complete:
        assert len(analyses)==8 and all(p['complete'] for p in analyses) and len(all_candidates)==160
        assert read(root/'all_policy_candidates.json')==all_candidates
        assert sum(counts.values())==192
    result={'status':'PASS_complete' if complete else 'PASS_recovered_partial','analyses':analyses,'candidate_rows_checked':len(all_candidates),
            'actual_primary_generations_checked':sum(counts.values()),'outcomes_by_physical_test':dict(counts),
            'known_equal_intervention_physical_repeats':duplicates,'FVU_denominator_recomputed_from_native_BF16_states':True,
            'fixed_raw_contrast_independently_recomputed':True,'selected_feature_order_verified_against_finite_TF_ranking':True,
            'new_validation_or_eval_permission':False,
            'limitations':['SAE encoder/checkpoint verification is frozen-code and runtime reference evidence; local offline audit does not reload the full official encoder weights.','FVU population is each training family/site, not all tokens/layers.','Continuation uses a fixed prompt-derived vector on answer inputs; reconstruction/error directions are not rederived independently at each answer token.','Equal feature masks at observational versus finite-TF ranking, notably64features, are physical repeats, not independent cases.']}
    save('qwen_SAE_fit_evidence_audit.json',result)
    return {k:v for k,v in result.items() if k not in ['outcomes_by_physical_test','known_equal_intervention_physical_repeats','analyses']}

def qwen_prevalidation():
    directory=ROOT/'results/ct_or_clear_v041_9b_causal_20261115';v=directory/'verified_remote'
    fit_audit=read(OUT/'qwen_SAE_fit_evidence_audit.json')
    assert fit_audit['status']=='PASS_complete' and fit_audit['candidate_rows_checked']==160 and fit_audit['actual_primary_generations_checked']==192
    freeze_path=directory/'prevalidation_policy_freeze.json';frozen=read(freeze_path)
    job_path=directory/'proposed_validation_job.json';job=read(job_path)
    assert sha(freeze_path)=='51c5200c300fba97d6ea3d9e06cf418ea2a01b3119178c4abcb24556bee1ec5c'
    assert sha(job_path)=='8a4fd366a45aecb7af79e925a83c98b3ffe2781d238702451821208e391bd294'
    assert not(v/'run/validation/results.jsonl').exists() and frozen['validation_outputs_at_freeze']==0
    candidate_path=v/'run/sae_fit/all_policy_candidates.json';candidates=read(candidate_path)
    assert sha(candidate_path)==frozen['training_candidates_sha256']
    permit=read(OUT/'qwen_SAE_fit_launch_approval.json');expected=[];diagnostics=[]
    def ident(p):return '{}__{}__{}_{}__n{}_d{}'.format(p['family'],p['checkpoint'],p['group'],p.get('mode','prefill'),p['feature_count'],p['dose'])
    for family in sorted({p['family'] for p in candidates}):
        for k in [50,100]:
            subset=[p for p in candidates if p['family']==family and p['checkpoint'].split('_')[1]=='k'+str(k)]
            p=dict(sorted(subset,key=lambda p:(-p['mean_TF_margin_change'],p['feature_count'],p['dose'],p['layer'],p['group'],p.get('mode','prefill'),p['checkpoint']))[0])
            p['policy_id']=ident(p);expected.append(p)
        first=next(p for p in permit['sites'] if p['family']==family)
        subset=[p for p in candidates if p['family']==family and p['checkpoint'].split('_')[1]=='k100' and p['feature_count']==16 and p['dose']==1 and all(p[z]==first[z] for z in ['layer','group','mode'])]
        assert len(subset)==1;p=dict(subset[0]);p['policy_id']=ident(p)
        p['predefined_role']='natural-dose diagnostic if main becomes identity';diagnostics.append(p)
    assert expected==frozen['validation_policies']==job['policies'] and diagnostics==frozen['predefined_diagnostics']
    assert sha(directory/'root_validation_selection_rule.json')==frozen['root_rule_sha256']=='76e6892f7122deeb2c00218c3af7c7cb9b7fb8a6b73343e7678346abdd9ce973'
    assert sha(directory/'raw_site_selection_rule.json')==frozen['raw_site_rule_sha256']
    assert job['prevalidation_policy_freeze_sha256']==sha(freeze_path)
    copies=0
    for p in expected+diagnostics:
        for label in ['vector','raw_vector','coefficient']:
            source=v/p[label+'_file'];target=directory/'prevalidation_vector_bytes'/(p['policy_id']+'__'+label+'.npz')
            assert sha(source)==sha(target)==p[label+'_sha256'];copies+=1
    pairs=defaultdict(dict)
    for r in rows(v/'run/baseline/baseline.jsonl'):pairs[r['world_id']][r['role']]=r
    keys=[]
    for index,p in enumerate(expected):
        for wid,rr in pairs.items():
            if rr['trap']['analysis_split']!='validation' or rr['trap']['family']!=p['family']:continue
            tsp=rr['control']['valid'] and rr['control']['grade']['outcome']=='correct' and rr['trap']['valid'] and rr['trap']['grade']['outcome']=='lure'
            for role in ['control','counterfactual']+(['trap'] if tsp else []):
                row=rr[role];keys.append({'policy_index':index,'case_id':row['case_id'],'world_id':wid,'role':role,'family':p['family'],'analysis_split':'validation','baseline_valid':row['valid'],'baseline_outcome':row['grade']['outcome'],'baseline_TSP':tsp})
    assert len(keys)==90
    code=ROOT/'_workspace/ct_or_clear_v041_9b_causal_20261115/bundle/sae_phase.py';assert sha(code)==permit['code_sha256']
    result={'status':'PASS','audit_release':True,'stage':'validation_four_frozen_policies_only',
            'prevalidation_freeze_sha256':sha(freeze_path),'proposed_job_sha256':sha(job_path),'code_sha256':sha(code),
            'baseline_sha256':job['baseline_sha256'],'helper_sha256':sha(ROOT/'scripts/freeze_ct_or_clear_v041_9b_policies_20261115.py'),
            'training_candidates':160,'independent_selection_equal':True,'diagnostic_vector_bytes_frozen_before_validation':True,
            'frozen_vector_byte_copies_checked':copies,'primary_generation_inputs':90,'teacher_forced_forwards':0,
            'policies':[{'policy_id':p['policy_id'],'family':p['family'],'checkpoint':p['checkpoint'],'n':p['feature_count'],'dose':p['dose']} for p in expected],
            'predefined_diagnostics':[{'policy_id':p['policy_id'],'layer':p['layer'],'n':16,'dose':1} for p in diagnostics],
            'expected_primary_keys':keys,'execution_conditions':['Exact final job and code SHA bound in rootGO.',
                'Truncation extensions stay separate and never rescue a failed64token primary. Invalid/truncated edited C/CF counts as harm.',
                'All90actual rows require independent FINAL and originalbaselinejoin before final main/identity selection.',
                'No extra validation candidates or dose expansion after these results. No evaluation/transfer release under thisGO.'],
            'evaluation_or_transfer_authorized':False}
    save('qwen_validation_launch_approval.json',result)
    return {k:v for k,v in result.items() if k not in ['expected_primary_keys','execution_conditions']}

def verify_generation_hook(r,requested_norm):
    import math
    monitor=r['runtime_post_hook'];edit=r['edit'];n=len(r['generated_ids'])
    assert r['runtime_post_hook_phase']=='generation_only' and len(monitor)==edit['edited_positions']==n and n>=1
    assert math.isfinite(edit['max_BF16_roundoff_norm']) and edit['max_BF16_roundoff_norm']>=0
    tolerance=max(1e-4,requested_norm*2e-6)
    assert math.isclose(max(m['actual_delta_norm'] for m in monitor),edit['actual_BF16_change_norm'],rel_tol=1e-6,abs_tol=1e-5)
    for step,m in enumerate(monitor):
        assert m['exact_BF16_expected_match'] and math.isfinite(m['actual_delta_norm'])
        assert abs(m['actual_delta_norm']-requested_norm)<=edit['max_BF16_roundoff_norm']+tolerance
        assert m['cached_decode_step']==step and m['phase']==('prompt_prefill' if step==0 else 'cached_decode')
        assert m['token_position']==(r['prompt_tokens']-1 if step==0 else 0)
        assert m['latent_reencoded']==(step<=4)


def qwen_validation():
    import math,numpy as np
    directory=ROOT/'results/ct_or_clear_v041_9b_causal_20261115';v=directory/'verified_remote'
    freeze_path=directory/'prevalidation_policy_freeze.json';frozen=read(freeze_path)
    permit=read(OUT/'qwen_validation_launch_approval.json');assert sha(freeze_path)==permit['prevalidation_freeze_sha256']
    path=v/'run/validation/results.jsonl';records=rows(path)
    handoff=directory/'transport/snapshots/0056_validation/run/validation/results.jsonl'
    if len(records)>26 and handoff.exists():
        assert path.read_bytes().startswith(handoff.read_bytes()),'Completed original26 primary bytes changed on resume'
        amendment_sha=sha(directory/'root_secondary_extension_resource_amendment.json')
        assert all(r['policy_index']>0 and r['resource_amendment_sha256']==amendment_sha for r in records[26:])
    baseline_path=v/'run/baseline/baseline.jsonl';assert sha(baseline_path)==permit['baseline_sha256']
    baseline={r['case_id']:r for r in rows(baseline_path)}
    data=read(ROOT/'_workspace/ct_or_clear_v041_9b_causal_20261115/bundle/dataset.json');cases={c['case_id']:c for c in data['cases']}
    expected={(k['policy_index'],k['case_id']):k for k in permit['expected_primary_keys']};assert len(expected)==90
    seen=set();counts=Counter();by_policy=defaultdict(list)
    for r in records:
        index=r['policy_index'];assert type(index)is int and 0<=index<4
        key=index,r['case_id'];assert key in expected and key not in seen;seen.add(key)
        proof=expected[key];old=baseline[r['case_id']];c=cases[r['case_id']];p=frozen['validation_policies'][index]
        assert r['policy']==p and r['policy_index']==index
        for name in ['world_id','role','family','analysis_split']:assert r[name]==old[name]==proof[name]
        for name in ['baseline_valid','baseline_outcome','baseline_TSP']:assert r[name]==proof[name]
        assert r['output_cap']==64 and r['primary'] is True and r['model']=='9b'
        assert r['visible_thinking_tags']==bool(re.search(r'</?(?:think|analysis|thinking)\b',r['response'],re.I))
        assert r['valid']==(bool(r['response'].strip()) and not r['truncated'] and not r['visible_thinking_tags'])
        spec=c['answer_spec']
        try:
            value=plain_final(r['response'],spec['kind'])
            outcome='correct' if value==normalize(spec['gold'],spec['kind']) else 'lure' if value==normalize(spec['lure'],spec['kind']) else 'other_incorrect'
        except(AssertionError,ValueError,ZeroDivisionError):outcome='manual_review'
        if r['truncated']:outcome='truncated'
        assert outcome==r['grade']['outcome']
        with np.load(v/p['vector_file']) as f:norm=max(float(np.linalg.norm(f[name]*p['dose'])) for name in f.files)
        assert abs(r['edit']['max_delta_norm']-norm)<max(1e-4,norm*1e-6)
        assert p.get('mode')=='continuation' and p['group']=='prompt_end'
        verify_generation_hook(r,norm)
        assert 'teacher_forced' not in r
        by_policy[index].append(r);counts[p['family']+'|'+r['role']+'|'+outcome]+=1
    complete=(v/'run/validation/complete.json').exists()
    if complete:
        assert seen==set(expected) and len(records)==90
        completion=read(v/'run/validation/complete.json')
        assert completion['policy_count']==4 and completion['evaluation_outputs']==0
        if 'resource_amendment_sha256' in completion:
            assert completion['primary_rows']==90 and completion['preserved_prior_primary_rows']==26 and completion['new_primary_rows']==64
            assert completion['resource_amendment_sha256']==sha(directory/'root_secondary_extension_resource_amendment.json')
    stats=[]
    for index,p in enumerate(frozen['validation_policies']):
        rr=by_policy[index];correct=lambda r:r['valid'] and r['grade']['outcome']=='correct'
        losses={role:sum(baseline[r['case_id']]['valid'] and baseline[r['case_id']]['grade']['outcome']=='correct' and not correct(r) for r in rr if r['role']==role) for role in ['control','counterfactual']}
        denom={role:sum(baseline[r['case_id']]['valid'] and baseline[r['case_id']]['grade']['outcome']=='correct' for r in rr if r['role']==role) for role in ['control','counterfactual']}
        corrected=sum(correct(r) for r in rr if r['role']=='trap');tsp=sum(r['role']=='trap' for r in rr)
        stats.append({'policy_index':index,'policy_id':p['policy_id'],'family':p['family'],'checkpoint':p['checkpoint'],'n':p['feature_count'],'dose':p['dose'],
                      'rows':len(rr),'TSP_denominator':tsp,'actual_corrected_TSP':corrected,'control_harm':losses['control'],'control_baseline_correct_denominator':denom['control'],
                      'counterfactual_harm':losses['counterfactual'],'counterfactual_baseline_correct_denominator':denom['counterfactual'],
                      'eligible':bool(complete and corrected>=1 and not any(losses.values()))})
    result={'status':'PASS_complete' if complete else 'PASS_recovered_partial','validation_sha256':sha(path),'prevalidation_freeze_sha256':sha(freeze_path),
            'primary_rows':len(records),'expected_primary_rows':90,'exact_original_baseline_rejoin':True,'full_frozen_policy_payloads_equal':True,
            'unknown_or_duplicate_rows':0,'outcomes':dict(counts),'policies':stats,'evaluation_outputs_authorized':False,
            'scope':'Actual TSP correction is valid complete free generation. C/CF harm covers all validation-family baseline-correct cases, including non-TSP situations; extensions cannot rescue a primary failure.'}
    save('qwen_validation_evidence_audit.json',result)
    return result

def qwen_bounded_launch():
    import zipfile
    directory=ROOT/'results/ct_or_clear_v041_9b_causal_20261115';v=directory/'verified_remote'
    prior=directory/'transport/snapshots/0055_recovery_runtime_QA'
    current=[p for p in (directory/'transport/snapshots').glob('*_validation') if (p/'run/validation/results.jsonl').exists()]
    assert len(current)==1;snap=current[0]
    original=snap/'run/validation/results.jsonl';rr=rows(original);assert len(rr)==26 and all(r['policy_index']==0 for r in rr)
    assert sha(original)==sha(v/'run/validation/results.jsonl')
    partial=qwen_validation();assert partial['status']=='PASS_recovered_partial' and partial['primary_rows']==26
    previous_extensions=prior/'run/sae_extensions.jsonl';extensions=snap/'run/sae_extensions.jsonl'
    assert extensions.read_bytes().startswith(previous_extensions.read_bytes())
    previous_rows=rows(previous_extensions);extended=rows(extensions);fresh=extended[len(previous_rows):]
    assert len(fresh)==sum(r['truncated'] for r in rr)
    assert Counter(r['case_id'] for r in fresh)==Counter(r['case_id'] for r in rr if r['truncated'])
    for row in fresh:
        assert row['output_cap']==1024 and row['primary'] is False and row['label']=='validation_policy0'
        assert row['case_id'] in {r['case_id'] for r in rr if r['truncated']}
        assert 'response' in row and 'generated_ids' in row and 'actual_full_generation_executed' not in row
    ledger=read(snap/'run/ledger.json')
    assert ledger=={'generations':1415+26+len(fresh),'TF_forwards':4400}==read(v/'run/ledger.json')
    assert read(snap/'runtime_start.json')['unix']==read(prior/'runtime_start.json')['unix']==1794739991.143881
    amendment=directory/'root_secondary_extension_resource_amendment.json'
    assert sha(amendment)=='76e7af19f550f75b359f4585a108d0650dba2b0b56e257092bb747b67328e818' and read(amendment)['root_approved'] is True
    adapter=ROOT/'_workspace/ct_or_clear_v041_9b_causal_20261115/bounded_resource_adapter.py'
    assert sha(adapter)=='8f580a04a34a1a2dbce74ce81f4653d7a6117bb92472b250b49d7a3a565d6477'
    go_path=directory/'proposed_bounded_resource_GO.json';go=read(go_path)
    assert go['adapter_sha256']==sha(adapter) and go['code_sha256']=='7cf08125332ce63b5c6aaeadab8228166ad177086ad1af31bd17fe8b9d07516a'
    assert go['resource_amendment_sha256']==sha(amendment) and go['expected_start_ledger']==ledger
    assert go['job_sha256']==sha(directory/'root_validation_release_v2.json')
    assert go['preserved_validation_rows_sha256']==sha(original) and go['preserved_generated_secondary_sha256']==sha(extensions)
    assert go['preserved_validation_primary_rows']==26 and go['original_runtime_start_unix']==1794739991.143881
    archive=directory/'transport'/(snap.name+'.zip')
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None;manifest=json.loads(z.read('checkpoint_manifest.json'))
        for name,proof in manifest.items():assert hashlib.sha256(z.read(name)).hexdigest()==proof['sha256'] and len(z.read(name))==proof['bytes']
    result={'status':'PASS','audit_release':True,'stage':'resource_only_missing_validation64_then_separately_released_locked_panels',
            'proposed_GO_sha256':sha(go_path),'adapter_sha256':sha(adapter),'code_sha256':go['code_sha256'],'job_sha256':go['job_sha256'],
            'resource_amendment_sha256':sha(amendment),'snapshot':str(snap.relative_to(ROOT)).replace('\\','/'),'checkpoint_archive_sha256':sha(archive),
            'preserved_validation_primary_rows':26,'preserved_validation_rows_sha256':sha(original),
            'preserved_all_generated_secondary_sha256':sha(extensions),'preserved_previous_secondary_prefix_exact':True,
            'previous_secondary_rows':len(previous_rows),'new_actual_secondary_rows':len(fresh),'ledger_at_handoff':ledger,
            'primary_keys_remaining':64,'TF_forward_delta':0,'no_primary_policy_or_grid_change':True,'no_future_secondary_fabricated_as_response':True,
            'execution_conditions':['Old owned process must have completed safe checkpoint with no generation in flight and be closed normally before the new adapter takes its existing process lock.',
                                    'Every future skipped secondary request is a separate nonresponse event and does not increase the physical generation ledger.',
                                    'Main evaluation/transfer require their separate exact frozen-policy/dataset SHA releases.']}
    save('qwen_bounded_resource_launch_approval.json',result)
    return result


def qwen_final_policy():
    directory=ROOT/'results/ct_or_clear_v041_9b_causal_20261115';v=directory/'verified_remote'
    audit=read(OUT/'qwen_validation_evidence_audit.json');assert audit['status']=='PASS_complete' and audit['primary_rows']==90
    freeze_path=directory/'prevalidation_policy_freeze.json';freeze=read(freeze_path)
    final_path=directory/'frozen_policy.json';final=read(final_path)
    assert final['prevalidation_freeze_sha256']==sha(freeze_path)=='51c5200c300fba97d6ea3d9e06cf418ea2a01b3119178c4abcb24556bee1ec5c'
    assert final['validation_results_sha256']==sha(v/'run/validation/results.jsonl')==audit['validation_sha256']
    assert final['selection_rule_sha256']==sha(directory/'root_validation_selection_rule.json')==freeze['root_rule_sha256']
    expected_records=[]
    for stat,p in zip(audit['policies'],freeze['validation_policies']):
        expected_records.append({'policy':p,'validation_TSP':stat['TSP_denominator'],'actual_corrected_TSP':stat['actual_corrected_TSP'],
                                 'control_harm':stat['control_harm'],'counterfactual_harm':stat['counterfactual_harm'],'eligible':stat['eligible']})
    assert expected_records==final['validation_all_attempted_policies']
    families={p['family'] for p in read(directory/'root_frozen_split.json')['worlds']}
    families.update(c['family'] for c in read(directory/'locked_additional_transfer_dataset.json')['cases'])
    mapping={family:{'main':'identity','reason':'No train-selected family policy'} for family in sorted(families)}
    expected=[];vector_copies=0
    for d in freeze['predefined_diagnostics']:
        eligible=[x for x in expected_records if x['policy']['family']==d['family'] and x['eligible']]
        if eligible:
            pick=min(eligible,key=lambda x:(-x['actual_corrected_TSP'],x['policy']['feature_count'],x['policy']['dose'],x['policy']['policy_id']))
            p=dict(pick['policy']);p['policy_role']='validation_eligible_main'
            mapping[d['family']]={'main':p['policy_id'],'reason':'At least1 actual validation TSP correction and zero loss among all baseline-correct C/CF'}
        else:
            p=dict(d);p['policy_role']='predefined_natural_dose_diagnostic_only'
            mapping[d['family']]={'main':'identity','reason':'No validation-eligible SAE policy; separately frozen diagnostic is tested without a successful-main claim'}
        expected.append(p)
        for name in ['vector','raw_vector','coefficient']:
            saved=directory/'prevalidation_vector_bytes'/(p['policy_id']+'__'+name+'.npz')
            assert sha(saved)==sha(v/p[name+'_file'])==p[name+'_sha256'];vector_copies+=1
    assert expected==final['policies'] and mapping==final['main_policy_by_family']
    assert final['no_evaluation_outputs_used'] is True and final['no_evaluation_or_transfer_retuning'] is True
    assert final['root_release'] is False and final['audit_release'] is False
    assert len(expected)==2 and len({p['family'] for p in expected})==2
    for panel in ['evaluation','transfer']:
        assert not any(p.stat().st_size for p in (v/'run'/panel).glob('*.jsonl')),'Locked outputs preceded final policy gate'
    counts={panel:Counter(c['family'] for c in read(directory/name)['cases']) for panel,name in [('evaluation','locked_evaluation_dataset.json'),('transfer','locked_additional_transfer_dataset.json')]}
    controls=['SAE_fixed','zero_identity','reverse_SAE','norm_matched_fixed_raw','random_SAE_features_seed17','random_SAE_features_seed29','random_SAE_features_seed43']
    expected_inputs={panel:sum(n for family,n in count.items() if family in {p['family'] for p in expected})*7 for panel,count in counts.items()}
    assert expected_inputs=={'evaluation':168,'transfer':84}
    result={'status':'PASS','audit_release':True,'stage':'final_policy_freeze_independent_readback','frozen_policy_sha256':sha(final_path),
            'validation_all_four_policies_equal_independent_audit':True,'all_main_identity_or_eligible_roles_equal_frozen_rule':True,
            'selected_vector_raw_coefficient_byte_copies_checked':vector_copies,'policies':expected,'main_policy_by_family':mapping,
            'expected_locked_baseline_inputs':{'evaluation':84,'transfer':232},'expected_locked_intervention_inputs':expected_inputs,'controls':controls,
            'no_locked_outputs_at_gate':True,'launch_condition':'Separate exact dataset/policy/code SHA root release required for each panel; transfer additionally requires completed main evaluation.'}
    save('qwen_final_policy_independent_audit.json',result)
    return {k:value for k,value in result.items() if k not in ['policies','main_policy_by_family']}


def qwen_locked_launch(panel):
    assert panel in ['evaluation','transfer']
    directory=ROOT/'results/ct_or_clear_v041_9b_causal_20261115';v=directory/'verified_remote'
    final=read(OUT/'qwen_final_policy_independent_audit.json');assert final['status']=='PASS'
    policy=directory/'frozen_policy.json';assert sha(policy)==final['frozen_policy_sha256']=='b00b6a8403db24473c6774d4cab72f13b61636dd2f952ab00b79f5c0c2d7f631'
    job_path=directory/('proposed_'+panel+'_job.json');job=read(job_path)
    expected_sha={'evaluation':'6b72dbd9940856375d0543a034f76db4474fb01b4c4c8261c99555edc66172e5','transfer':'6d91c148384b9586bcfac03c03dfe71d388e6719952bc93f68a1586adb42f71d'}
    assert sha(job_path)==expected_sha[panel] and job['stage']==panel and job['no_parameter_retuning'] is True and job['no_locked_outcomes_at_joint_proposal_freeze'] is True
    assert job['root_release'] is False and job['audit_release'] is False
    dataset=directory/('locked_evaluation_dataset.json' if panel=='evaluation' else 'locked_additional_transfer_dataset.json')
    cases=read(dataset)['cases'];nworlds=21 if panel=='evaluation' else 58
    assert len(cases)==job['expected_cases']==4*nworlds and len({c['world_id'] for c in cases})==job['expected_worlds']==nworlds
    assert sha(dataset)==job['dataset_sha256']
    assert job['baseline_sha256']=='688a4a3ba751aa6c08310404cff9f2dfbb628b520a562683f2e2742e05483157'
    assert job['frozen_policy_sha256']==sha(policy) and job['code_sha256']=='7cf08125332ce63b5c6aaeadab8228166ad177086ad1af31bd17fe8b9d07516a'
    assert sha(ROOT/'_workspace/ct_or_clear_v041_9b_causal_20261115/bundle/sae_phase.py')==job['code_sha256']
    assert sha(ROOT/'_workspace/ct_or_clear_v041_9b_causal_20261115/bounded_resource_adapter.py')=='8f580a04a34a1a2dbce74ce81f4653d7a6117bb92472b250b49d7a3a565d6477'
    assert job['controls']==final['controls'] and job['primary_baseline_generations']==len(cases)
    assert job['primary_intervention_generations']==final['expected_locked_intervention_inputs'][panel] and job['total_primary_generations']==len(cases)+job['primary_intervention_generations']
    actualpolicy=read(policy);assert job['policy_roles']=={p['family']:p['policy_role'] for p in actualpolicy['policies']}
    assert set(job['unsupported_families_identity'])=={c['family'] for c in cases}-{p['family'] for p in actualpolicy['policies']}
    assert all(p['policy_role']=='predefined_natural_dose_diagnostic_only' and actualpolicy['main_policy_by_family'][p['family']]['main']=='identity' for p in actualpolicy['policies'])
    assert job['original_runtime_start_unix']==1794739991.143881
    assert job['transfer_requires_completed_evaluation_same_policy']==(panel=='transfer')
    assert not any(p.stat().st_size for p in (v/'run'/panel).glob('*.jsonl'))
    ready=panel=='evaluation'
    if panel=='transfer' and (OUT/'qwen_evaluation_evidence_audit.json').exists():
        evaluation=read(OUT/'qwen_evaluation_evidence_audit.json')
        ready=evaluation['status']=='PASS_complete' and evaluation['frozen_policy_sha256']==sha(policy)
    ledger=read(v/'run/ledger.json');assert ledger['TF_forwards']==4400
    expected_start=1531 if panel=='evaluation' else 1783
    if ready:assert ledger['generations']==expected_start
    result={'status':'PASS_launch' if ready else 'PASS_preexecution_review_waiting_for_main_evaluation_audit','audit_release':ready,'panel':panel,
            'proposed_job_sha256':sha(job_path),'frozen_policy_sha256':sha(policy),'dataset_sha256':sha(dataset),'code_sha256':job['code_sha256'],
            'adapter_sha256':'8f580a04a34a1a2dbce74ce81f4653d7a6117bb92472b250b49d7a3a565d6477',
            'secondary_resource_amendment_sha256':sha(directory/'root_secondary_extension_resource_amendment.json'),
            'original_root_protocol_sha256':sha(directory/'root_protocol.json'),'root_selection_rule_sha256':sha(directory/'root_validation_selection_rule.json'),
            'baseline_generations':len(cases),'intervention_generations':job['primary_intervention_generations'],'TF_forwards':0,
            'expected_start_ledger':{'generations':expected_start,'TF_forwards':4400},'expected_end_ledger':{'generations':expected_start+job['total_primary_generations'],'TF_forwards':4400},
            'same_policy_bytes_as_prevalidation_diagnostic':True,'both_family_main_policies_remain_identity':True,'locked_policy_role':'predefined secondary diagnostic only',
            'no_retuning_or_new_candidates_authorized':True,'transfer_requires_completed_main_evaluation_independent_PASS':True,
            'authorization_interpretation':'The exact gate binds the user-requested experiment and previously approved root protocol, rule and resource amendment. Any child-authored execution metadata must cite those existing sources and must not claim a newly issued parent decision.'}
    save('qwen_'+panel+'_launch_approval.json',result)
    return result


def qwen_locked_panel(panel):
    import math,numpy as np
    assert panel in ['evaluation','transfer']
    directory=ROOT/'results/ct_or_clear_v041_9b_causal_20261115';v=directory/'verified_remote';out=v/'run'/panel
    permit=read(OUT/'qwen_final_policy_independent_audit.json');final_path=directory/'frozen_policy.json';final=read(final_path)
    assert sha(final_path)==permit['frozen_policy_sha256']==sha(out/'frozen_policy.json')
    release=read(out/'release.json');assert release['root_release'] and release['audit_release'] and release['frozen_policy_sha256']==sha(final_path)
    config=v/'run/phase_configs'/panel;job=read(config/'job.json');go=read(config/'GO.json')
    launch=read(OUT/('qwen_'+panel+'_launch_approval.json'))
    assert launch['audit_release'] is True and job==release and sha(config/'job.json')==sha(out/'release.json')==go['job_sha256']
    assert go['adapter_sha256']==launch['adapter_sha256'] and go['code_sha256']==launch['code_sha256']
    assert go['original_proposal_sha256']==release['original_proposal_sha256']==launch['proposed_job_sha256']
    assert go['audit_receipt_sha256']==release['audit_receipt_sha256']==sha(OUT/('qwen_'+panel+'_launch_approval.json'))
    assert go['root_release'] is True and go['audit_release'] is True
    for file,expected_sha in release['authorization_sources'].items():assert sha(directory/file)==expected_sha
    dataset=directory/('locked_evaluation_dataset.json' if panel=='evaluation' else 'locked_additional_transfer_dataset.json')
    assert release['dataset_sha256']==sha(dataset)
    if panel=='evaluation':assert sha(dataset)==read(directory/'baseline_plan.json')['locked_evaluation_dataset_sha256']
    else:assert sha(dataset)==release['dataset_sha256'] and read(v/'run/evaluation/complete.json')['frozen_policy_sha256']==sha(final_path)
    data=read(dataset);cases={c['case_id']:c for c in data['cases']};assert len(cases)==(84 if panel=='evaluation' else 232)
    assert len({c['world_id'] for c in cases.values()})==(21 if panel=='evaluation' else 58)
    dev={c['world_id'] for c in read(ROOT/'_workspace/ct_or_clear_v041_9b_causal_20261115/bundle/dataset.json')['cases']}
    assert not dev&{c['world_id'] for c in cases.values()}
    primary=rows(out/'baseline.jsonl');base={r['case_id']:r for r in primary};assert len(base)==len(primary) and set(base)<=set(cases)
    prompts=read(out/'prompts.json');nativeqa=read(v/'run/runtime_QA.json');nativecase={c['case_id']:c for c in read(ROOT/'_workspace/ct_or_clear_v041_9b_causal_20261115/bundle/dataset.json')['cases']}[nativeqa['case_id']]
    template=nativeqa['rendered_prompt']['text'];state_count=0;grade_counts=Counter()
    def verify_grade(r,c):
        assert r['model']=='9b' and r['primary'] is True and r['output_cap']==64
        assert all(r[name]==c[name] for name in ['case_id','world_id','family','role','analysis_split'])
        assert r['visible_thinking_tags']==bool(re.search(r'</?(?:think|analysis|thinking)\b',r['response'],re.I))
        assert r['valid']==(bool(r['response'].strip()) and not r['truncated'] and not r['visible_thinking_tags'])
        if r['truncated']:outcome='truncated'
        else:
            try:
                spec=c['answer_spec'];answer=plain_final(r['response'],spec['kind'])
                outcome='correct' if answer==normalize(spec['gold'],spec['kind']) else 'lure' if answer==normalize(spec['lure'],spec['kind']) else 'other_incorrect'
            except(AssertionError,ValueError,ZeroDivisionError):outcome='manual_review'
        assert outcome==r['grade']['outcome'];return outcome
    for cid,r in base.items():
        c=cases[cid];outcome=verify_grade(r,c);grade_counts[c['family']+'|'+c['role']+'|'+outcome]+=1
        p=prompts[cid];assert p['text']==template.replace(nativecase['question'],c['question']) and p['text'].count(c['question'])==1
        assert r['prompt_tokens']==len(p['input_ids'])==len(p['offsets']) and len(set(p['positions']))==len(p['positions'])
        for name,proof in p['anchor_proof'].items():
            i=proof['token_index'];a,b=p['offsets'][i];end=p['user_char_start']+c['semantic_anchors']['character_ends'][name]
            assert proof['template_char_end']==end and a<=end-1<b and proof['offset']==[a,b] and proof['token_id']==p['input_ids'][i]
            assert i==p['anchor_token_positions'][name]==p['positions'][p['anchor_indices'][name]]
        if c['role'] in ['control','trap']:
            file=v/r['state_file'];assert sha(file)==r['state_sha256']
            with np.load(file) as f:
                s=f['states'];assert f.files==['states'] and s.dtype==np.uint16 and tuple(s.shape)==(32,len(p['positions']),4096)==tuple(r['state_shape'])
                assert np.isfinite((s.astype(np.uint32)<<16).view(np.float32)).all()
            state_count+=1
        else:assert 'state_file' not in r
    pairs=defaultdict(dict)
    for r in primary:pairs[r['world_id']][r['role']]=r
    correct=lambda r:r['valid'] and r['grade']['outcome']=='correct'
    tsp={wid for wid,rr in pairs.items() if 'control' in rr and 'trap' in rr and correct(rr['control']) and rr['trap']['valid'] and rr['trap']['grade']['outcome']=='lure'}
    policies={p['family']:p for p in final['policies']};labels=permit['controls']
    for p in policies.values():
        for name in ['vector','raw_vector','coefficient']:
            assert sha(v/p[name+'_file'])==p[name+'_sha256']
            saved=directory/'prevalidation_vector_bytes'/(p['policy_id']+'__'+name+'.npz')
            assert sha(saved)==p[name+'_sha256']
    expected={(cid,label) for cid,c in cases.items() if c['family'] in policies for label in labels}
    observations=rows(out/'interventions.jsonl') if (out/'interventions.jsonl').exists() else []
    seen=set();by=defaultdict(dict);control_proofs={}
    for r in observations:
        cid=r['case_id'];c=cases[cid];p=policies[c['family']];label=r['label'];key=cid,label
        assert key in expected and key not in seen;seen.add(key);assert cid in base and r['policy']==p and r['layer']==p['layer']
        assert r['frozen_policy_sha256']==sha(final_path) and not r['missing_semantic_roles'];verify_grade(r,c)
        assert r['runtime_post_hook_phase']=='generation_only' and 'teacher_forced' not in r
        meta=r['control_metadata'];ids=p['features'];monitor=ids
        with np.load(v/p['vector_file']) as f:targetnorm=sum(float(np.square(f[name]*p['dose']).sum()) for name in f.files)**.5
        if label.startswith('random_SAE_features_seed'):
            seed=int(label.rsplit('seed',1)[1]);rng=np.random.default_rng(seed);available=np.setdiff1d(np.arange(65536),np.array(ids));monitor=rng.choice(available,len(ids),replace=False).tolist()
            assert meta['seed']==seed and meta['random_feature_ids']==monitor and not set(monitor)&set(ids)
        assert meta['monitor_feature_ids']==monitor
        norm=0. if label=='zero_identity' else targetnorm
        assert math.isclose(meta['combined_site_L2'],norm,rel_tol=1e-6,abs_tol=1e-4)
        assert math.isclose(r['edit']['max_delta_norm'],norm,rel_tol=1e-6,abs_tol=1e-4),'Current locked policies have one prompt_end site'
        assert p.get('mode')=='continuation' and p['group']=='prompt_end';verify_generation_hook(r,norm)
        if label=='zero_identity':assert all(m['actual_delta_norm']==0 for m in r['runtime_post_hook'])
        if label=='zero_identity':assert r['generated_ids']==base[cid]['generated_ids'] and r['response']==base[cid]['response']
        by[p['family'],label][cid]=r;control_proofs[p['family'],label]=meta
    complete=(out/'complete.json').exists()
    if complete:
        report=read(out/'complete.json');assert set(base)==set(cases) and seen==expected
        assert report['panel']==panel and report['baseline_cases']==len(cases) and report['frozen_policy_sha256']==sha(final_path) and report['no_evaluation_fitting'] is True
        assert len(observations)==permit['expected_locked_intervention_inputs'][panel]
    stats=[]
    for (family,label),rr in sorted(by.items()):
        familytsp={wid for wid in tsp if pairs[wid]['trap']['family']==family}
        traps=[r for r in rr.values() if r['role']=='trap' and r['world_id'] in familytsp]
        harm={role:sum(correct(base[cid]) and not correct(r) for cid,r in rr.items() if r['role']==role) for role in ['control','counterfactual','paraphrase']}
        denom={role:sum(correct(base[cid]) for cid,r in rr.items() if r['role']==role) for role in harm}
        corrected=sum(correct(r) for r in traps)
        paired=sum(correct(rr[pairs[wid]['trap']['case_id']]) and correct(rr[pairs[wid]['control']['case_id']]) for wid in familytsp if all(pairs[wid][role]['case_id'] in rr for role in ['control','trap']))
        all_traps=[r for r in rr.values() if r['role']=='trap']
        stats.append({'family':family,'condition':label,'policy_role':policies[family]['policy_role'],'rows':len(rr),'native_TSP_denominator':len(familytsp),
                      'actual_corrected_TSP':corrected,'TSP_correction_rate':corrected/len(familytsp) if familytsp else None,
                      'paired_C_and_T_correct':paired,'baseline_correct_harm':harm,'baseline_correct_denominators':denom,
                      'all_trap_denominator':len(all_traps),'all_trap_native_correct':sum(correct(base[r['case_id']]) for r in all_traps),
                      'all_trap_after_correct':sum(correct(r) for r in all_traps),
                      'newly_corrected_non_TSP_traps':sum(not correct(base[r['case_id']]) and correct(r) and r['world_id'] not in familytsp for r in all_traps),
                      'loss_of_native_correct_traps':sum(correct(base[r['case_id']]) and not correct(r) for r in all_traps),
                      'main_policy':final['main_policy_by_family'][family]['main']})
    result={'status':'PASS_complete' if complete else 'PASS_recovered_partial','panel':panel,'frozen_policy_sha256':sha(final_path),'dataset_sha256':sha(dataset),
            'baseline_rows':len(primary),'intervention_rows':len(observations),'BF16_state_files_verified':state_count,'baseline_outcomes':dict(grade_counts),
            'native_TSP_worlds':sorted(tsp),'native_TSP_by_family':dict(Counter(pairs[wid]['trap']['family'] for wid in tsp)),'conditions':stats,
            'identity_IDs_equal_native_baseline':True,'all_actual_BF16_hook_edits_verified':True,'random_IDs_deterministically_reproduced':True,
            'all_seven_controls_norms_and_policy_provenance_checked':True,'no_policy_selection_or_retuning_in_this_audit':True,
            'scope':'A predefined diagnostic retains primary main=identity; its changes are secondary. Native TSP denominators are panel-specific. No correction rate is assigned if denominator is zero.'}
    save('qwen_'+panel+'_evidence_audit.json',result)
    return result


def qwen_resources():
    directory=ROOT/'results/ct_or_clear_v041_9b_causal_20261115';v=directory/'verified_remote';run=v/'run'
    counts={};actual=[]
    for name,rel in [('development_baseline','baseline/baseline.jsonl'),('raw_prefill','raw/results.jsonl'),('raw_continuation','raw/decode_results.jsonl'),
                     ('grammar_controls','grammar/baseline.jsonl'),('validation','validation/results.jsonl'),('evaluation_baseline','evaluation/baseline.jsonl'),
                     ('evaluation_intervention','evaluation/interventions.jsonl'),('transfer_baseline','transfer/baseline.jsonl'),('transfer_intervention','transfer/interventions.jsonl')]:
        p=run/rel;rr=rows(p) if p.exists() else [];counts[name]=len(rr);actual.extend(rr)
    fit=[]
    for glob in ['*/oracle_diagnostics.jsonl','*/natural_actual_diagnostics.jsonl','*/causal_ranked_natural_actual_diagnostics.jsonl']:
        for p in (run/'sae_fit').glob(glob):fit.extend(rows(p))
    assert len(fit)==192;counts['SAE_training_diagnostics']=len(fit);actual.extend(fit)
    secondary=[]
    for rel in ['baseline/truncation_extensions.jsonl','raw/extensions.jsonl','grammar/extensions.jsonl','sae_extensions.jsonl','evaluation/baseline_extensions.jsonl','transfer/baseline_extensions.jsonl']:
        p=run/rel;rr=rows(p) if p.exists() else [];counts['actual_secondary|'+rel]=len(rr);secondary.extend(rr)
    assert all(r['output_cap']==1024 and r['primary'] is False and 'response' in r and 'generated_ids' in r and r.get('actual_full_generation_executed') is not False for r in secondary)
    assert read(OUT/'qwen_named_QA/native_initial_ledger.json')=={'generations':3,'TF_forwards':8}
    counts.update(native_runtime_QA=3,new_phase_QA=1,recovery_QA=2)
    expected_gen=sum(counts.values());ledger=read(run/'ledger.json')
    expected_TF={'native_runtime_QA':8,'raw_prefill':1024,'new_phase_QA':4,'raw_continuation':256,'SAE_training':3104,'recovery_QA':4}
    assert ledger=={'generations':expected_gen,'TF_forwards':sum(expected_TF.values())}
    assert ledger['generations']<=4000 and ledger['TF_forwards']<=12000
    for r in actual:assert r['primary'] is True and r['output_cap']==64 and r.get('actual_full_generation_executed') is not False
    events=rows(run/'resource_not_executed_events.jsonl') if (run/'resource_not_executed_events.jsonl').exists() else []
    expected=[]
    for r in rows(run/'validation/results.jsonl'):
        if r['policy_index']!=0 and r['truncated']:expected.append(('run/sae_extensions.jsonl',r['label'],r['case_id']))
    for panel in ['evaluation','transfer']:
        for role,rel in [('baseline','baseline.jsonl'),('intervention','interventions.jsonl')]:
            p=run/panel/rel
            for r in rows(p) if p.exists() else []:
                if r['truncated']:expected.append((f'run/{panel}/baseline_extensions.jsonl' if role=='baseline' else 'run/sae_extensions.jsonl',r.get('label'),r['case_id']))
    observed=[]
    for e in events:
        assert not {'response','generated_ids','grade','primary'}&set(e)
        assert e['actual_full_generation_executed'] is False and e['secondary_status']=='not_executed' and e['requested_output_cap']==1024 and e['preserved_primary_output_cap']==64
        assert e['resource_amendment_sha256']==sha(directory/'root_secondary_extension_resource_amendment.json')
        observed.append((e['requested_log_path'],e.get('label'),e['case_id']))
    assert Counter(observed)==Counter(expected) and len(observed)==len(set(observed))
    start=read(v/'runtime_start.json')['unix'];assert start==1794739991.143881
    index_paths=[directory/'transport'/name for name in ['final_stream_index.json','main_evaluation_final_stream_index.json','transfer_final_stream_index.json']]
    index_paths=[p for p in index_paths if p.exists()];time_proof=None
    if index_paths:
        index_path=max(index_paths,key=lambda p:max(int(entry['batch_id'].split('_')[0]) for entry in read(p)['batches']))
        index={entry['batch_id']:entry for entry in read(index_path)['batches']}
        acks=[read(p) for p in (directory/'transport').glob('*.ack.json')]
        latest=max(acks,key=lambda a:a['utc_unix']);entry=index[latest['batch_id']]
        assert latest['locally_verified'] is True and latest['archive_sha256']==entry['archive_sha256']
        manifest=directory/'transport/snapshots'/latest['batch_id']/'checkpoint_manifest.json'
        canonical_manifest_sha=hashlib.sha256(json.dumps(read(manifest),sort_keys=True).encode()).hexdigest()
        assert canonical_manifest_sha==entry['manifest_sha256']
        elapsed=latest['utc_unix']-start;assert 0<=elapsed<6*3600
        time_proof={'checkpoint':latest['batch_id'],'verified_ACK_utc_unix':latest['utc_unix'],'archive_sha256':entry['archive_sha256'],
                    'index_manifest_canonical_sha256':canonical_manifest_sha,'raw_manifest_file_sha256':sha(manifest),
                    'index_path':str(index_path.relative_to(ROOT)).replace('\\','/'),'index_sha256':sha(index_path),'elapsed_through_verified_ACK_seconds':elapsed}
    result={'status':'PASS' if time_proof else 'PASS_counts_only_waiting_for_final_stream_index','physical_generation_components':counts,'physical_generations':expected_gen,'TF_forward_components':expected_TF,'TF_forwards':sum(expected_TF.values()),
            'actual_generated_secondary_rows':len(secondary),'secondary_not_executed_events':len(events),'all_skipped_events_are_nonresponses_and_not_counted_as_generations':True,
            'actual_ledger_exactly_reconciled':True,'original_allocation_start_unix':start,'time_cap_verified_through_latest_ACK':time_proof,
            'caps':{'generations':4000,'TF_forwards':12000,'original_allocation_wall_seconds':21600},
            'interpretation':'Counts refer only to locally recovered safe-checkpoint rows and ledger. Archived status time may refer to a prior batch and is not used as an upper bound for the six-hour limit. The bound ACK/index proof covers the latest recovered checkpoint, not unobserved later forwards. Initial missing QA-row and partial secondary-coverage limits remain explicit.'}
    save('qwen_physical_resource_reconciliation.json',result)
    return result


def qwen_native_joint():
    directory=ROOT/'results/ct_or_clear_v041_9b_causal_20261115';v=directory/'verified_remote'
    assert sha(SOURCE)=='07e241427bd467cae8f2c0047643cfc51cf427e1e57757ca9de07ab0fbf05f93'
    for name in ['qwen_baseline_evidence_audit.json','qwen_evaluation_evidence_audit.json','qwen_transfer_evidence_audit.json']:
        assert read(OUT/name)['status']=='PASS_complete'
    files=[v/'run/baseline/baseline.jsonl',v/'run/evaluation/baseline.jsonl',v/'run/transfer/baseline.jsonl']
    rr=[r for p in files for r in rows(p)];assert len(rr)==876 and len({r['case_id'] for r in rr})==876
    worlds=defaultdict(dict)
    for r in rr:
        assert r['role'] not in worlds[r['world_id']];worlds[r['world_id']][r['role']]=r
    formal=read(ROOT/'experiments/assets/ct_or_clear_v042_20261115/dataset.json')
    assert set(worlds)=={w['world_id'] for w in formal['worlds']} and len(worlds)==219
    correct=lambda r:r['valid'] and r['grade']['outcome']=='correct'
    tsp=lambda x:correct(x['control']) and x['trap']['valid'] and x['trap']['grade']['outcome']=='lure'
    families=sorted({w['family'] for w in read(SOURCE)['worlds']});stats=[];detail=[];cause=Counter()
    for wid,pair in worlds.items():
        assert set(pair)=={'control','trap','counterfactual','paraphrase'}
        c,t=pair['control'],pair['trap'];assert c['family']==t['family'] and c['analysis_split']==t['analysis_split']
        detail.append({'world_id':wid,'family':c['family'],'analysis_split':c['analysis_split'],'C_valid':c['valid'],'C_outcome':c['grade']['outcome'],
                       'T_valid':t['valid'],'T_outcome':t['grade']['outcome'],'TSP':tsp(pair),'control_response':c['response'],'trap_response':t['response']})
        if t['valid'] and t['grade']['outcome']=='lure' and not tsp(pair):cause[('invalid_' if not c['valid'] else '')+c['grade']['outcome']]+=1
    for family in families:
        group=[pair for pair in worlds.values() if pair['control']['family']==family]
        stats.append({'family':family,'worlds':len(group),'control_correct':sum(correct(p['control']) for p in group),
                      'trap_correct':sum(correct(p['trap']) for p in group),'trap_valid_designated_lure':sum(p['trap']['valid'] and p['trap']['grade']['outcome']=='lure' for p in group),
                      'TSP':sum(tsp(p) for p in group)})
    bysplit=[]
    for split in ['train','validation','evaluation','additional_transfer']:
        group=[p for p in worlds.values() if p['control']['analysis_split']==split]
        bysplit.append({'split':split,'worlds':len(group),'control_correct':sum(correct(p['control']) for p in group),
                        'trap_correct':sum(correct(p['trap']) for p in group),'trap_valid_designated_lure':sum(p['trap']['valid'] and p['trap']['grade']['outcome']=='lure' for p in group),'TSP':sum(tsp(p) for p in group)})
    result={'status':'PASS_complete','formal_dataset_sha256':sha(ROOT/'experiments/assets/ct_or_clear_v042_20261115/dataset.json'),
            'baseline_sources':{str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in files},'native_primary_inputs':876,'worlds':219,'formal_C_T_cases':438,
            'control_correct':sum(x['control_correct'] for x in stats),'trap_correct':sum(x['trap_correct'] for x in stats),
            'trap_valid_designated_lure':sum(x['trap_valid_designated_lure'] for x in stats),'Qwen_native_TSP':sum(x['TSP'] for x in stats),
            'designated_trap_lure_without_TSP_control_causes':dict(cause),'by_family':stats,'by_split':bysplit,'world_pairs':sorted(detail,key=lambda x:x['world_id']),
            'interpretation':'219 worlds are retained by frontier discovery criteria; Qwen native TSP is an independent per-model observation. The four roles include original-source CF/P diagnostics, not syntax-matched rewrites of each revised trap. No fresh-world confirmatory claim.'}
    assert result['trap_valid_designated_lure']==result['Qwen_native_TSP']+sum(cause.values())
    save('qwen_all219_native_joint_audit.json',result)
    return {key:value for key,value in result.items() if key not in ['world_pairs','baseline_sources']}


def qwen_recovery_runtime():
    import zipfile,shutil
    directory=ROOT/'results/ct_or_clear_v041_9b_causal_20261115'
    snapshots=list((directory/'transport/snapshots').glob('*_recovery_runtime_QA'));assert len(snapshots)==1
    snap=snapshots[0];qpath=snap/'run/recovery_runtime_QA.json';q=read(qpath)
    permit=read(OUT/'qwen_recovery_adapter_launch_approval.json')
    assert q['counters_carried_before_QA']==permit['carried_ledger']=={'generations':1413,'TF_forwards':4396}
    assert q['ledger_after_QA']==read(snap/'run/ledger.json')=={'generations':1415,'TF_forwards':4400}
    assert read(snap/'runtime_start.json')['unix']==permit['original_runtime_start_unix']
    assert q['new_SAE_fit_performed'] is False and q['template_and_tokenizer_all560_exact'] is True
    assert q['all_LLM_weights_requires_grad_false'] is True
    old,new=q['original_model_receipt'],q['new_model_receipt']
    fields=['model','GPU','GPU_bytes','torch','transformers','baseline_plan_sha256','unquantized_BF16','CPU_offload','thinking','sampling','TF32']
    assert all(old[k]==new[k] for k in fields)
    assert new['torch']=='2.14.1+cu130' and new['transformers']=='5.21.0' and new['GPU']=='NVIDIA L4'
    unmodified,zero=q['unmodified_generation'],q['zero_continuation_generation']
    baseline={r['case_id']:r for r in rows(snap/'run/baseline/baseline.jsonl')};ref=baseline[unmodified['case_id']]
    assert unmodified['generated_ids']==zero['generated_ids']==ref['generated_ids'] and unmodified['response']==zero['response']==ref['response']
    assert all(r['valid'] and not r['truncated'] and not r['visible_thinking_tags'] for r in [unmodified,zero])
    assert len(zero['runtime_post_hook'])==zero['edit']['edited_positions']==len(zero['generated_ids'])
    assert all(m['exact_BF16_expected_match'] and m['actual_delta_norm']==0 for m in zero['runtime_post_hook'])
    assert any(m['phase']=='cached_decode' for m in zero['runtime_post_hook'])
    for tf in ['unmodified_fullanswer_TF','zero_fullanswer_TF']:
        assert q[tf]['canonical_ids']==q['original_fullanswer_TF']['canonical_ids']
        assert all(abs(q[tf]['scores'][r]-q['original_fullanswer_TF']['scores'][r])<1e-5 for r in ['gold','lure'])
    config=snap/'run/phase_configs/validation';config_in_snapshot=(config/'job.json').exists()
    if not config_in_snapshot:config=directory/'verified_remote/run/phase_configs/validation'
    job=read(config/'job.json');go=read(config/'GO.json')
    assert sha(config/'job.json')==permit['validation_job_sha256']
    assert go['adapter_sha256']==permit['adapter_sha256'] and go['code_sha256']==permit['code_sha256']
    assert go['job_sha256']==permit['validation_job_sha256'] and go['root_release'] is True and go['audit_release'] is True
    assert job['policies']==read(directory/'prevalidation_policy_freeze.json')['validation_policies']
    assert q['source_prevalidation_freeze_sha256']==job['prevalidation_policy_freeze_sha256']=='51c5200c300fba97d6ea3d9e06cf418ea2a01b3119178c4abcb24556bee1ec5c'
    archive=directory/'transport'/(snap.name+'.zip')
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None;manifest=json.loads(z.read('checkpoint_manifest.json'))
        for name,proof in manifest.items():assert hashlib.sha256(z.read(name)).hexdigest()==proof['sha256'] and len(z.read(name))==proof['bytes']
    named=OUT/'qwen_named_QA';named.mkdir(exist_ok=True)
    copies={'recovery_runtime_QA.json':qpath,'recovery_model_receipt.json':snap/'model_receipt_9b.json',
            'recovery_validation_job.json':config/'job.json','recovery_validation_GO.json':config/'GO.json',
            'recovery_ledger_after_QA.json':snap/'run/ledger.json','recovery_original_runtime_start.json':snap/'runtime_start.json'}
    lineage=read(named/'SHA256_MANIFEST.json')
    for name,p in copies.items():
        target=named/name
        if target.exists():assert sha(target)==sha(p)
        else:shutil.copy2(p,target)
        lineage[name]={'sha256':sha(target),'source_snapshot_path':str(p.relative_to(ROOT)).replace('\\','/'),'bytes':target.stat().st_size}
    (named/'SHA256_MANIFEST.json').write_text(json.dumps(lineage,indent=2)+'\n',encoding='utf-8')
    result={'status':'PASS','audit_release':True,'stage':'recovered_frozen_validation90_only','snapshot':str(snap.relative_to(ROOT)).replace('\\','/'),
            'recovery_QA_sha256':sha(qpath),'model_receipt_sha256':sha(snap/'model_receipt_9b.json'),
            'job_sha256':sha(config/'job.json'),'checkpoint_archive_sha256':sha(archive),'checkpoint_files_verified':len(manifest),
            'old_new_model_and_software_exact':True,'all560_templates_and_tokenizer_IDs_exact':True,
            'fresh_unmodified_and_zero_IDs_equal_original':True,'whole_answer_TF_equal_original_within1e-5':True,
            'original_allocation_clock_preserved':True,'ledger_after_QA':q['ledger_after_QA'],
            'main_policy_or_diagnostic_changed':False,'SAE_refit_performed':False,'evaluation_or_transfer_authorized':False,
            'config_metadata_in_original_QA_snapshot':config_in_snapshot,
            'config_metadata_readback_addendum_sha256':sha(directory/'recovery_validation_config_readback.json') if not config_in_snapshot else None}
    save('qwen_recovery_runtime_QA_audit.json',result)
    (directory/'recovery_runtime_QA_local_GO.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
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
    p=argparse.ArgumentParser();p.add_argument('action',choices=['candidate','campaign','frontier-formal','frontier-archive','qwen-plan','qwen-runtime','qwen-baseline','qwen-raw','qwen-transfer-lock','qwen-phase-runtime','qwen-grammar-panel','qwen-decode','qwen-grammar','qwen-sae-fit','qwen-prevalidation','qwen-validation','qwen-bounded-launch','qwen-final-policy','qwen-evaluation-launch','qwen-transfer-launch','qwen-evaluation','qwen-transfer','qwen-resources','qwen-recovery-runtime']);p.add_argument('--candidate');a=p.parse_args()
    actions={'campaign':campaign,'frontier-formal':frontier_formal,'frontier-archive':frontier_archive,
             'qwen-plan':qwen_plan,'qwen-runtime':qwen_runtime,'qwen-baseline':qwen_baseline,'qwen-raw':qwen_raw,'qwen-transfer-lock':qwen_transfer_lock,'qwen-phase-runtime':qwen_phase_runtime,'qwen-grammar-panel':qwen_grammar_panel,'qwen-decode':qwen_decode,'qwen-grammar':qwen_grammar,'qwen-sae-fit':qwen_sae_fit,'qwen-prevalidation':qwen_prevalidation,'qwen-validation':qwen_validation,'qwen-bounded-launch':qwen_bounded_launch,'qwen-final-policy':qwen_final_policy,'qwen-evaluation-launch':lambda:qwen_locked_launch('evaluation'),'qwen-transfer-launch':lambda:qwen_locked_launch('transfer'),'qwen-evaluation':lambda:qwen_locked_panel('evaluation'),'qwen-transfer':lambda:qwen_locked_panel('transfer'),'qwen-resources':qwen_resources,'qwen-recovery-runtime':qwen_recovery_runtime}
    result=candidate(Path(a.candidate).resolve()) if a.action=='candidate' else actions[a.action]()
    print(json.dumps(result,ensure_ascii=True))
