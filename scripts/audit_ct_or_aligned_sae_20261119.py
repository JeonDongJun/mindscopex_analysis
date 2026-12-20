"""Independent CPU-only checks for the 1119 aligned-site study."""
from pathlib import Path
from collections import Counter,defaultdict
from fractions import Fraction
import argparse,hashlib,json,re

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/ct_or_aligned_steering_audit_20261119'
BANK=ROOT/'experiments/assets/ct_or_clear_workrate_balanced_20261119'
read=lambda p:json.loads(p.read_text(encoding='utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
ROLES={'control','trap','counterfactual','paraphrase'}
FACTS=['worker_count','per_worker_rate','workload','parallelism_assumptions']

def save(name,value):
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf8')

def number(text):
    matches=re.findall(r'(?<!\w)\d+(?!\w)',text)
    assert len(matches)==1,(text,matches)
    return int(matches[0])

def clause(text):
    text=text.strip().removesuffix('.').replace('; ', ', and ')
    return text[0].lower()+text[1:]

def data_audit():
    p=BANK/'dataset.json';s=BANK/'pre_response_split.json'
    assert sha(p)=='8348422aee37fd72e308253cf517036c240e8844c2731919eab528c74d048ba9'
    assert sha(s)=='1324d1961dd3b43da33ab6472035e5134d2e7a0a115aac280e39a0b13257c99c'
    data=read(p);split=read(s)
    assert data['world_count']==96 and data['case_count']==384 and data['status']=='offline_generated_not_TSP_validated'
    worlds={w['world_id']:w for w in data['worlds']};cases={c['case_id']:c for c in data['cases']}
    assert len(worlds)==len(data['worlds'])==96 and len(cases)==len(data['cases'])==384
    by=defaultdict(dict);groups=defaultdict(list);triples={};anchors=0;scope_cases=[]
    for c in cases.values():
        assert c['role'] not in by[c['world_id']];by[c['world_id']][c['role']]=c
    for wid,w in worlds.items():
        assert set(by[wid])==ROLES and w['fact_roles']==FACTS and w['cue_fact_index']==1
        facts=w['facts'];cf=w['cf_facts'];assert len(facts)==len(cf)==4
        n,r,j=map(number,facts[:3]);cfj=number(cf[2])
        assert n in [2,3,4] and r in [1,2,3,4] and j>0 and cfj==n*j
        assert not re.search(r'\d',facts[3]) and cf[:2]==facts[:2] and cf[3]==facts[3]
        gold,lure,cf_lure=Fraction(j,n*r),Fraction(j,r),Fraction(cfj,r)
        assert gold in [2,3,5,7] and gold!=lure and lure!=cf_lure and cfj//(n*r)==lure
        assert w['answer_spec']=={'kind':'number','gold':str(gold),'lure':str(lure)}
        assert w['cf_answer_spec']=={'kind':'number','gold':str(lure),'lure':str(cf_lure)}
        assert w['oracle']=={'operation':'parallel_work','workers':n,'rate':r,'items':j}
        assert w['cf_oracle']=={'operation':'parallel_work','workers':n,'rate':r,'items':cfj}
        assert w['query']==w['cf_query'] and '?' in w['query']
        groups[w['context_family_id']].append((n,gold,r,wid));triples[wid]=(n,r,j)
        assert w['analysis_split']==w['partition']==split['world_splits'][wid]==split['group_splits'][w['context_family_id']]
        for role,c in by[wid].items():
            actual=cf if role=='counterfactual' else facts;q=c['question'];sem=c['semantic_anchors']
            assert c['source_facts']==actual and c['source_query']==w['query']
            assert c['answer_spec']==(w['cf_answer_spec'] if role=='counterfactual' else w['answer_spec'])
            assert c['world_id']==wid and c['family']=='work_rate' and c['analysis_split']==c['partition']==w['partition']
            assert Counter(map(int,re.findall(r'(?<!\w)\d+(?!\w)',q)))==Counter([n,r,cfj if role=='counterfactual' else j])
            if role in ['control','paraphrase']:
                expected=' '.join(actual if role=='control' else list(reversed(actual)))+'\n'+w['query']
            else:
                subject=w['render_cue_subject'];assert actual[1].startswith(subject+' ')
                predicate=actual[1][len(subject)+1:].removesuffix('.')
                expected=subject+', in the same situation in which '+', and '.join(clause(actual[i]) for i in [0,2,3])+', '+predicate+'.\n'+w['query']
            assert q==expected
            if r==1:
                assert not re.search(r'\b1 (?:square )?(?:metres|grams|litres|kilograms|centimetres)\b',q)
                assert re.search(r'\b1 (?:square )?(?:metre|gram|litre|kilogram|centimetre)\b',q)
            proof=sem['fact_proof'];assert len(proof)==4 and {a['source_fact_index'] for a in proof}==set(range(4))
            occupied=[]
            for a in proof:
                i=a['source_fact_index'];fragments=a['fragments'];assert a['fact_role']==FACTS[i]
                assert fragments and a['last_fragment_end']==max(f['end'] for f in fragments)
                assert sem['character_ends'][f'fact_{i}_end']==a['last_fragment_end']
                for f in fragments:
                    assert 0<=f['start']<f['end']<=len(q);occupied.append((f['start'],f['end']))
                rendered=' '.join(q[f['start']:f['end']] for f in fragments)
                if role in ['trap','counterfactual']:
                    assert rendered==(actual[i].removesuffix('.') if i==1 else clause(actual[i]))
                else:assert rendered==actual[i]
                anchors+=1
            ordered=sorted(occupied);assert all(a[1]<=b[0] for a,b in zip(ordered,ordered[1:]))
            query_start=q.index(w['query']);query_end=query_start+w['query'].index('?')+1
            assert sem['character_ends']['query_end']==query_end and sem['character_ends']['query_full_end']==len(q)
            assert all(a['last_fragment_end']<=query_start for a in proof)
            for alias,index in [('workforce_fact_end',0),('rate_fact_end',1),('workload_fact_end',2),('parallelism_fact_end',3)]:
                assert sem['character_ends'][alias]==sem['character_ends'][f'fact_{index}_end']
            for name,end in sem['character_ends'].items():
                state=sem['prefix_scope'][name];complete=[];partial=[];notstarted=[]
                assert state['character_prefix_end']==end
                for a in proof:
                    future=[f for f in a['fragments'] if f['end']>end]
                    consumed=[f for f in a['fragments'] if f['start']<end]
                    (complete if not future else partial if consumed else notstarted).append(a['fact_role'])
                    detail=next(x for x in state['fact_fragment_status'] if x['fact_role']==a['fact_role'])
                    assert detail['consumed_fragments']==[{'start':f['start'],'end':min(f['end'],end),'text':q[f['start']:min(f['end'],end)]} for f in a['fragments'] if f['start']<end]
                    assert detail['future_fragments']==[{'start':max(f['start'],end),'end':f['end']} for f in a['fragments'] if f['end']>end]
                assert state['completed_fact_roles']==complete and state['straddling_or_partially_read_fact_roles']==partial and state['not_started_fact_roles']==notstarted
            wf=sem['prefix_scope']['workforce_fact_end']
            if role in ['control','trap','counterfactual']:
                assert wf['completed_fact_roles']==['worker_count']
                assert wf['straddling_or_partially_read_fact_roles']==(['per_worker_rate'] if role in ['trap','counterfactual'] else [])
                assert not re.search(r'\d', ''.join(x['text'] for d in wf['fact_fragment_status'] if d['fact_role']=='per_worker_rate' for x in d['consumed_fragments']))
            scope_cases.append({'case_id':c['case_id'],'workforce_completed':wf['completed_fact_roles'],'workforce_partial':wf['straddling_or_partially_read_fact_roles']})
    fullcross={(n,Fraction(g)) for n in [2,3,4] for g in [2,3,5,7]}
    assert len(groups)==8 and all(len(x)==12 and {(n,g) for n,g,r,w in x}==fullcross for x in groups.values())
    assert all(Counter(r for nn,g,r,w in x if nn==n)==Counter([1,2,3,4]) for x in groups.values() for n in [2,3,4])
    assert Counter(t[1] for t in triples.values())=={1:24,2:24,3:24,4:24}
    triple_counts=Counter(triples.values());assert len(triple_counts)==48 and set(triple_counts.values())=={2}
    order=sorted(groups,key=lambda k:hashlib.sha256((split['split_seed']+'|'+k).encode()).hexdigest())
    assert split['group_splits']=={k:'discovery' if i<4 else 'calibration' if i<6 else 'locked_final' for i,k in enumerate(order)}
    assert split['source_sha256']==sha(p)
    cohorts={name:{w for w in worlds if worlds[w]['partition']==name} for name in ['discovery','calibration','locked_final']}
    assert {k:len(v) for k,v in cohorts.items()}=={'discovery':48,'calibration':24,'locked_final':24}
    oldpaths=[ROOT/'experiments/assets/ct_or_clear_v03_20261115/dataset.json',ROOT/'experiments/assets/ct_or_clear_v042_20261115/dataset.json',ROOT/'experiments/assets/ct_or_clear_workrate_transfer_20261116/dataset.json']
    oldworlds=[];oldcases=[]
    for path in oldpaths:
        old=read(path);oldworlds+=old['worlds'];oldcases+=old['cases']
    assert not set(worlds)&{w['world_id'] for w in oldworlds} and not set(cases)&{c['case_id'] for c in oldcases}
    oldtexts={c['question'] for c in oldcases};assert not oldtexts&{c['question'] for c in cases.values()}
    oldnumeric=[w.get('source_world',w) for w in oldworlds if w['family']=='work_rate']
    assert all('oracle' in w for w in oldnumeric)
    oldtriples={(w['oracle']['workers'],w['oracle']['rate'],w['oracle']['items']) for w in oldnumeric}
    overlap=sorted(w for w,t in triples.items() if t in oldtriples)
    cohortsets={k:{triples[w] for w in ids} for k,ids in cohorts.items()}
    cross_overlap={a+'|'+b:len(cohortsets[a]&cohortsets[b]) for a,b in [('discovery','calibration'),('discovery','locked_final'),('calibration','locked_final')]}
    result={'status':'PASS_offline_data_only','dataset_sha256':sha(p),'split_sha256':sha(s),'worlds':96,'cases':384,'all4role_questions_independently_reconstructed':True,
            'all_actual_text_numbers_and_unique_gold_lure_recomputed':True,'all_CF_old_lure_becomes_gold':True,'fact_spans_checked':anchors,
            'all_prefix_fragment_scopes_recomputed':True,'workforce_C_T_completed_roles_equal':['worker_count'],'workforce_T_extra_partial':['per_worker_rate_subject_only_no_numeric_rate'],
            'all8groups_complete_N_gold_cross':True,'rates1to4_seen_perN_pergroup':True,'unique_numeric_triples':len(triple_counts),'each_numeric_triple_repeated':2,
            'old_primary_numeric_triple_overlap_worlds':overlap,'split_world_counts':{k:len(v) for k,v in cohorts.items()},
            'split_unique_numeric_triples':{k:len(v) for k,v in cohortsets.items()},'split_pair_numeric_triple_overlap':cross_overlap,
            'new_world_case_question_ids':True,'rate1_singular_units_checked':True,'model_or_API_calls':0,'TSP_validated':False,
            'interpretation':'Context transfer with repeated answer labels and numeric triples. Calibration has2newwording contexts but12 unique calculations; final24 numeric triples overlap discovery. Do not claim unseen numerical or answer-label generalization.'}
    save('data_independent_audit.json',result);save('prefix_scope_independent_audit.json',{'status':'PASS','cases':scope_cases})
    return result

def protocol_audit():
    path=ROOT/'results/ct_or_clear_9b_aligned_sae_20261119/root_protocol.json';protocol=read(path)
    assert sha(path)=='41832dd5e3913a162941f61b38e0924a27e4a737d2496c8449c8461d3e343b21'
    master=read(BANK/'dataset.json');split=read(BANK/'pre_response_split.json')
    assert protocol['dataset_sha256']==sha(BANK/'dataset.json') and protocol['pre_response_split_sha256']==sha(BANK/'pre_response_split.json')
    assert protocol['model']=='Qwen/Qwen3.5-9B' and protocol['model_revision']=='c202236235762e1c871ad0ccb60c8ee5ba337b9a'
    assert protocol['thinking'] is False and protocol['sampling'] is False and protocol['weights_frozen']
    assert protocol['primary_output_tokens']==64 and protocol['secondary_extensions'] is False
    assert protocol['budgets']=={'physical_generation_attempts':4000,'teacher_forced_or_additional_forwards':12000,'concurrent_owned_GPU':1,'original_allocation_hours':4,'primary_checkpoint_target':25,'primary_checkpoint_hard_max':50}
    bindings={}
    for name,info in split['panels'].items():
        p=ROOT/info['file'];data=read(p)
        assert sha(p)==info['sha256']==protocol['panel_sha256'][p.name]
        assert len(data['worlds'])==info['worlds'] and len(data['cases'])==info['cases']
        for field,key in [('worlds','world_id'),('cases','case_id')]:
            expected={x[key]:x for x in master[field] if x['partition']==name}
            actual={x[key]:x for x in data[field]}
            assert actual==expected and len(actual)==len(data[field])
        bindings[name]={'file':info['file'],'sha256':sha(p),'worlds':len(data['worlds']),'cases':len(data['cases'])}
    assert split['model_responses_at_assignment']==0 and split['response_dependent_selection'] is False
    patch=protocol['patching'];assert patch['layers']==list(range(32)) and patch['maximum_fresh_TSP_worlds']==8 and len(patch['locations'])==3
    assert protocol['SAE']['K']==[50,100] and protocol['SAE']['maximum_checkpoints']==4 and protocol['SAE']['doses']==[.5,1]
    assert protocol['SAE']['feature_pool_maximum']==16 and protocol['SAE']['maximum_actual_policies']==8
    assert protocol['training_and_calibration_primary_eligibility']['loss_of_native_correct_any_C_T_CF_P']==0
    assert protocol['training_and_calibration_primary_eligibility']['maximum_calibration_policies']==2
    assert protocol['final']['maximum_unique_policies']==2 and len(protocol['final']['controls'])==7
    base_max=8+48*4+8*32*3+8*12*4+24*4+2*24*4+24*4+2*7*24*4
    decomposition_max=4*8*len(protocol['SAE']['decomposition'])
    optional_old_max=8+4*32*3
    assert base_max==3080 and decomposition_max==224 and optional_old_max==392
    assert base_max+decomposition_max+optional_old_max<=4000
    result={'status':'PASS_protocol_and_input_binding_only','root_protocol_sha256':sha(path),'panels':bindings,
            'all_panel_questions_facts_specs_and_metadata_exact_master_objects':True,'group_split_pre_response_recorded':True,
            'conservative_primary_generation_bound_all7_decompositions_per_checkpoint':base_max+decomposition_max,
            'with_optional_old_reference':base_max+decomposition_max+optional_old_max,
            'forwards_expected_for_max16_feature_scoring_plus8_baseline_pairs':4*16*8*2+8*2,
            'interpretive_requirements':['Training and calibration each require at least2 native-correctCF, never pooled.','Calibration needs at least2TSP corrections acrossbothcalcontexts and no native-correct losses.','Missing rawlatents remainunavailable; delivery normalization divides observed sums byallpanelTSP.','Bundle positivity follows frozen strictpositive signed sum; perfeature uses stated tolerance.','L31 firstcontent is readout control, not primary.'],
            'execution_release':False,'note':'Worker/code/initial bundle and actual runtime QA remain separately required before any model experiment.'}
    save('protocol_and_panel_audit.json',result);return result

def module_review():
    bundle=ROOT/'_workspace/ct_or_clear_9b_aligned_sae_20261119/bundle'
    expected={'aligned_native.py':'f753ca548f8771ff9cc5ef972710dbbe056f59c6d5931d2d1af9780414500652',
              'sae_tools.py':'fab9233630773aad9eed75d683b70517d01e7615883cd77cbc7ffd1ca8f33e72',
              'aligned_selection.py':'a7994f92bcc2b2f1e30a30b9efd284fc18554ad5469b83ee633531e6ae1bd1db'}
    for name,value in expected.items():assert sha(bundle/name)==value
    fixture=read(ROOT/'results/ct_or_clear_9b_aligned_sae_20261119/selection_helper_QA.json')
    assert fixture['selection_source_sha256']==expected['aligned_selection.py'] and fixture['model_calls']==0 and fixture['status']=='PASS'
    assert fixture['test_source_sha256']==sha(ROOT/'scripts/check_ct_or_clear_aligned_selection_20261119.py')
    result={'status':'PASS_reviewed_modules_only','module_SHA256':expected,'independent_source_review':True,
            'root_fixture_receipt_verified':True,'root_synthetic_fixture_count':len(fixture['checks']),'root_fixtures_reexecuted_by_auditor':False,
            'findings':['One-shot directBF16 replacement and consumed-prefix first-content boundary are correctly separated from teacherforcing.',
                        'Fullanswer secondary score edits the actual forecast index and sums accepted terminal-token probabilities.',
                        'Unavailable state masks prevent encoding zero placeholders; contrast support denominator includes allfitTSP.',
                        'Nuisance estimation uses available both-correct cases, sameN/gold means or equalcell-weight fallback.',
                        'Negative candidates require rawT support at50%allfitTSP and2groups; min4availablefitpairs approved pre-model.',
                        'Delivery keeps missing rawbefore None and retains allpanelTSP denominator.',
                        'Exact cohort binding is required by orchestration; policy_metrics cannot be given a filtered baseline subset.',
                        'Primary site selector excludes L31firstcontent readout and requires actual corrections across2groups.',
                        'Final selection is restricted to trainingeligible shortlist; predeclared diagnostic is distinct and configduplicates collapse.'],
            'caller_requirements':['All7 finalcontrols monitor ORIGINAL target IDs; appliedbasisIDs are separate.',
                                   'Stageworker must bind policy vector/coefficient/data/job SHA to each cohort.',
                                   'Save only stage-specific prompts, not all cached discovery+calibration prompts.',
                                   'Pending immutable NPZ transport plus cumulative metadata, not repeated allNPZ.'],
            'execution_release':False,'note':'Stageworker, frozen executionmanifest/bundle and actualQA remain pending.'}
    save('module_source_review.json',result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['data','protocol','modules']);args=p.parse_args()
    print(json.dumps({'data':data_audit,'protocol':protocol_audit,'modules':module_review}[args.action](),ensure_ascii=True))
