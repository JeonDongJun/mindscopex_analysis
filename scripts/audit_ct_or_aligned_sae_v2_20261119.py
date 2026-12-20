"""Independent CPU-only checks for the 1119 aligned-site study."""
from pathlib import Path
from collections import Counter,defaultdict
from fractions import Fraction
import argparse,hashlib,json,re

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/ct_or_aligned_steering_audit_20261119/v2'
BANK=ROOT/'experiments/assets/ct_or_clear_workrate_balanced_v2_20261119'
REPLAY_OUTPUT=None
read=lambda p:json.loads(p.read_text(encoding='utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
ROLES={'control','trap','counterfactual','paraphrase'}
FACTS=['worker_count','per_worker_rate','workload','parallelism_assumptions']

def save(name,value):
    destination=REPLAY_OUTPUT if REPLAY_OUTPUT is not None else OUT
    destination.mkdir(parents=True,exist_ok=True)
    value=json.loads(json.dumps(value,ensure_ascii=False,allow_nan=False))
    if REPLAY_OUTPUT is not None:
        assert read(OUT/name)==value,('Independent replay differs from frozen audit receipt',name)
    target=destination/name
    if target.exists():
        assert read(target)==value,('Existing audit receipt differs; preserve it and investigate instead of overwriting',name)
        return
    target.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')

def number(text):
    matches=re.findall(r'(?<!\w)\d+(?!\w)',text)
    assert len(matches)==1,(text,matches)
    return int(matches[0])

def parse_response(text):
    clean=lambda value:value.strip().strip('`* _').strip()
    def parse(value):
        value=value.strip(' \t\r\n"\'`$').removesuffix('%').strip().removesuffix('.').replace(',','')
        assert re.fullmatch(r'[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:\s*/\s*[+-]?\d+)?',value)
        return Fraction(value.replace(' ',''))
    markers=list(re.finditer(r'(?im)^\s*(?:\*\*)?FINAL(?:\s+ANSWER)?\s*(?:\*\*)?\s*:\s*',text))
    if markers:return parse(clean(text[markers[-1].end():]))
    try:return parse(clean(text))
    except (AssertionError,ValueError,ZeroDivisionError):
        lines=[clean(line) for line in text.splitlines() if line.strip()];assert lines
        return parse(lines[-1])

def verify_response(row,case,stops):
    assert all(row[k]==case[k] for k in ['case_id','world_id','family','role','analysis_split','context_family_id'])
    ids=row['generated_ids'];assert ids and len(ids)<=64 and all(type(i)is int and i>=0 for i in ids)
    assert row['model']=='9b' and row['primary'] and row['output_cap']==64
    eos=ids[-1] in stops;truncated=len(ids)>=64 and not eos
    thinking=bool(re.search(r'</?(?:think|analysis|thinking)\b',row['response'],re.I))
    try:
        answer=parse_response(row['response']);spec=case['answer_spec']
        outcome='correct' if answer==Fraction(spec['gold']) else 'lure' if answer==Fraction(spec['lure']) else 'other_incorrect'
    except (AssertionError,ValueError,ZeroDivisionError):outcome='manual_review'
    if truncated:outcome='truncated'
    valid=bool(row['response'].strip()) and eos and not truncated and not thinking and outcome in ['correct','lure','other_incorrect']
    assert row['grade']['outcome']==outcome and row['valid']==valid and row['eos_terminated']==eos
    assert row['truncated']==truncated and row['visible_thinking_tags']==thinking
    return outcome

def independent_rr(ids,worlds,label,priority=None,limit=8):
    seed='ct_or_aligned1119_selection_v1'
    h=lambda value:hashlib.sha256((seed+'|'+value).encode()).hexdigest()
    buckets={g:[] for g in {worlds[w]['context_family_id'] for w in ids}}
    for wid in ids:buckets[worlds[wid]['context_family_id']].append(wid)
    for values in buckets.values():values.sort(key=lambda wid:((priority or {}).get(wid,0),h(label+'|'+wid)))
    order=sorted(buckets,key=lambda group:h(label+'|group|'+group));out=[]
    while len(out)<limit and any(buckets.values()):
        for group in order:
            if buckets[group] and len(out)<limit:out.append(buckets[group].pop(0))
    return out

def clause(text):
    text=text.strip().removesuffix('.').replace('; ', ', and ')
    return text[0].lower()+text[1:]

def data_audit():
    p=BANK/'dataset.json';s=BANK/'pre_response_split.json'
    assert sha(p)=='1458d2f59b1ff9be0da7461d7c6bf4e84399a82fa3f6660b5b1d0c319c3d3785'
    assert sha(s)=='8381f2939d82b458d4b0695d9a649bcb3cbe5ef1bc166b2f3979c1aeaf116d62'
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
        assert gold in [12,14,22,24] and gold!=lure and lure!=cf_lure and cfj//(n*r)==lure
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
    fullcross={(n,Fraction(g)) for n in [2,3,4] for g in [12,14,22,24]}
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
    expected_old=['07e241427bd467cae8f2c0047643cfc51cf427e1e57757ca9de07ab0fbf05f93','8b22e9abf062678cdb77ce14caf61d92b8a8123f75449e53073757e773bed2ff','02050b100ef8c5f4471fb326ea67c13d4919ea728ac118919f4bba16d73bf457']
    assert [sha(p) for p in oldpaths]==expected_old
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
    path=ROOT/'results/ct_or_clear_9b_aligned_sae_20261119/root_protocol_v2.json';protocol=read(path)
    assert sha(path)=='4c61a7ee93c4e005e46fc7d949356e34a5ced86bb1b3dd6eb7109763fd104112'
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
            'forwards_expected_for_max16_feature_scoring_plus_baselines_at2sites':4*16*8*2+2*8*2,
            'interpretive_requirements':['Training and calibration each require at least2 native-correctCF, never pooled.','Calibration needs at least2TSP corrections acrossbothcalcontexts and no native-correct losses.','Missing rawlatents remainunavailable; delivery normalization divides observed sums byallpanelTSP.','Bundle positivity follows frozen strictpositive signed sum; perfeature uses stated tolerance.','L31 firstcontent is readout control, not primary.'],
            'execution_release':False,'note':'Worker/code/initial bundle and actual runtime QA remain separately required before any model experiment.'}
    save('protocol_and_panel_audit.json',result);return result

def output_classes():
    data=read(BANK/'dataset.json');oldbank=ROOT/'experiments/assets/ct_or_clear_workrate_balanced_20261119'
    assert sha(oldbank/'dataset.json')=='8348422aee37fd72e308253cf517036c240e8844c2731919eab528c74d048ba9'
    assert sha(ROOT/'scripts/build_ct_or_clear_workrate_balanced_20261119.py')=='2aff8983d453fc2929df05214ba4077fe8abffe4289bb4e148a21a92af2978eb'
    assert sha(ROOT/'results/ct_or_clear_9b_aligned_sae_20261119/root_protocol.json')=='41832dd5e3913a162941f61b38e0924a27e4a737d2496c8449c8461d3e343b21'
    old=read(oldbank/'dataset.json');oldcases={c['case_id']:c for c in old['cases']}
    by=defaultdict(lambda:defaultdict(list))
    for c in data['cases']:
        previous=oldcases[c['case_id'].replace('ctwr19v2_','ctwr19_')]
        assert c['partition']==previous['partition'] and c['context_family_id']==previous['context_family_id']
        assert c['source_facts'][:2]==previous['source_facts'][:2] and c['source_facts'][3]==previous['source_facts'][3]
        def erased(row):
            proof=next(x for x in row['semantic_anchors']['fact_proof'] if x['source_fact_index']==2)
            assert len(proof['fragments'])==1;span=proof['fragments'][0]
            return row['question'][:span['start']]+'<WORKLOAD_FACT>'+row['question'][span['end']:]
        assert erased(c)==erased(previous)
        for label in ['gold','lure']:
            x=Fraction(c['answer_spec'][label]);assert x.denominator==1 and x>0
            by[c['role']][label].append(int(x))
    def composite(x):return any(x%d==0 for d in range(2,int(x**.5)+1))
    records={}
    for role in sorted(by):
        records[role]={}
        for label,values in by[role].items():
            assert len(values)==96 and all(x%2==0 and composite(x) for x in values)
            digits=dict(Counter(len(str(x)) for x in values))
            if role!='counterfactual' or label=='gold':assert digits=={2:96}
            else:assert digits=={2:32,3:64}
            records[role][label]={'count':len(values),'digit_counts':digits,'even':96,'composite':96,'min':min(values),'max':max(values),'labels':dict(Counter(values))}
    result={'status':'PASS_output_classes_and_preservation','dataset_sha256':sha(BANK/'dataset.json'),
            'all384_questions_identical_to_v1_outside_workload_fact':True,'V1_dataset_builder_protocol_unchanged':True,
            'all_main_gold_and_lure_two_digit_even_composite':True,'CF_gold_two_digit_even_composite':True,
            'CF_lure_two_digit_count':32,'CF_lure_three_digit_count':64,'by_role':records,
            'pre_model_change_not_response_adaptation':True,'model_calls':0,
            'limits':'Magnitude/order and sparse answer-label overlap remain; CF lure digit length varies withN. This is context transfer, not unseen-number evaluation.'}
    save('output_class_and_v1_preservation_audit.json',result);return result

def module_review():
    bundle=ROOT/'_workspace/ct_or_clear_9b_aligned_sae_20261119/bundle'
    expected={'aligned_native.py':'c1cdfccccac1e4d9aefc96ac15abd9e0cdbcdcf08a501e3e50e58177374ec582',
              'sae_tools.py':'08ab93b164cad75ef412fb26c014c00c6e77f82e9e47f1e04051c59bbdb8d89a',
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

def initial_source_audit():
    import ast,zipfile
    study=ROOT/'results/ct_or_clear_9b_aligned_sae_20261119';work=ROOT/'_workspace/ct_or_clear_9b_aligned_sae_20261119';bundle=work/'bundle'
    receipt=read(study/'initial_source_freeze_receipt.json');manifest=read(bundle/'source_manifest.json');plan=read(bundle/'baseline_plan.json')
    assert sha(bundle/'source_manifest.json')==receipt['source_manifest_sha256']=='be3dfc4608983dd30d54735e15b2a197392b867c68ce562362fe1b9b664ad06e'
    assert sha(bundle/'baseline_plan.json')==receipt['plan_sha256']=='bddacdf93eaf26876803e1caf5d1571f1670179253048e9558a8774eadd384ed'
    assert sha(bundle/'worker.py')==receipt['worker_sha256']=='464c7c254af38c276f30750a8417c37f1f3a58d2ca4d8f4c01fc72b75ba164b4'
    assert manifest==receipt['source_manifest'] and len(manifest)==13
    for name,proof in manifest.items():
        p=bundle/name;assert p.stat().st_size==proof['bytes'] and sha(p)==proof['sha256']
        if p.suffix=='.py':ast.parse(p.read_text(encoding='utf8'))
    assert plan['root_protocol_sha256']==sha(bundle/plan['root_protocol_file'])==sha(study/'root_protocol_v2.json')=='4c61a7ee93c4e005e46fc7d949356e34a5ced86bb1b3dd6eb7109763fd104112'
    assert plan['source_manifest_sha256']==sha(bundle/'source_manifest.json')
    assert plan['dataset_master_sha256']==sha(BANK/'dataset.json') and plan['pre_response_split_sha256']==sha(BANK/'pre_response_split.json')
    assert plan['initial_dataset_sha256']==sha(bundle/'discovery_dataset.json')==sha(BANK/'discovery_dataset.json')
    assert plan['panel_sha256']==read(study/'root_protocol_v2.json')['panel_sha256']
    oldplan=read(ROOT/'_workspace/ct_or_clear_9b_small_steering_20261116/bundle/baseline_plan.json')
    assert plan['models']==oldplan['models'] and plan['model_order']==['9b'] and plan['system']==oldplan['system']
    for name,value in [('thinking',False),('sampling',False),('dtype','bfloat16'),('CPU_offload',False),('TF32',False),('max_new_tokens',64),('weights_frozen',True),('secondary_extensions',False)]:assert plan[name]==value
    assert plan['software']=={'torch':'2.14.1+cu130','transformers':'5.21.0','accelerate':'1.15.0','huggingface_hub':'1.33.0','numpy':'2.4.6'}
    assert plan['root_budget']==read(study/'root_protocol_v2.json')['budgets'] and plan['planned_primary_upper_bound']==3304 and plan['permitted_optional_old_reference_upper_bound']==3696
    assert plan['complete_plan_SHA_mandatory_in_every_job_and_GO'] and plan['source_manifest_excludes_self_and_plan']
    assert 'baseline_plan.json' not in manifest and 'source_manifest.json' not in manifest
    pure=read(study/'native_pure_QA.json');assert pure['all_checks_PASS'] and pure['model_or_GPU_calls']==0
    for name,value in pure['source_sha256'].items():assert sha(bundle/name)==value
    selector=read(study/'selection_helper_QA.json')
    assert selector['selection_source_sha256']==sha(bundle/'aligned_selection.py') and selector['model_calls']==0
    assert selector['test_source_sha256']==sha(ROOT/'scripts/check_ct_or_clear_aligned_selection_20261119.py')
    assert sha(bundle/'aligned_selection.py')=='a7994f92bcc2b2f1e30a30b9efd284fc18554ad5469b83ee633531e6ae1bd1db'
    archive=work/'initial_source_bundle.zip';assert sha(archive)==receipt['bundle_sha256']=='135ad0209a287b10087f0c1bf38b918e7e91aaa283b7db7916bf92f2fd009dc4'
    assert archive.stat().st_size==receipt['bundle_bytes']==188945
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and set(z.namelist())==set(receipt['bundle_members'])==set(manifest)|{'source_manifest.json','baseline_plan.json'}
        assert len(z.namelist())==len(set(z.namelist()))==15
        for name in z.namelist():
            assert Path(name).name==name and not re.search(r'[<>:"/\\|?*\x00-\x1f]',name)
            assert z.read(name)==(bundle/name).read_bytes()
        payload=read(bundle/'discovery_dataset.json');assert len(payload['cases'])==192 and len(payload['worlds'])==48
        assert {c['partition'] for c in payload['cases']}=={'discovery'} and {w['partition'] for w in payload['worlds']}=={'discovery'}
        assert not {'calibration_dataset.json','locked_final_dataset.json','final_dataset.json'}&set(z.namelist())
    assert receipt['discovery_inputs']==192 and receipt['calibration_inputs']==receipt['final_inputs']==0
    assert receipt['model_calls']==receipt['new_GPU_allocations']==0
    result={'status':'PASS_frozen_initial_source','preallocation_release':True,'execution_release':False,
            'root_protocol_sha256':plan['root_protocol_sha256'],'plan_sha256':sha(bundle/'baseline_plan.json'),
            'source_manifest_sha256':sha(bundle/'source_manifest.json'),'worker_sha256':sha(bundle/'worker.py'),
            'bundle_sha256':sha(archive),'bundle_bytes':archive.stat().st_size,'source_members':15,
            'discovery_inputs':192,'calibration_inputs':0,'final_inputs':0,'model_order':['9b'],'OFF_native_BF16_pinned_model':True,
            'one_shot_semantic_hook_source_review_PASS':True,'accepted_stop_mass_secondary_score':True,
            'root5_selection_and5_prefix_guard_receipts_verified':True,'all_source_plan_manifest_bytes_bound':True,
            'pending':['Allocate at mostoneownedGPU and bind actualallocationepoch.','Issue separate exact QA8generation+4TF job/rootGO/auditGO before Native model load or forward.','ActualQA before/after/donor/logits evidence mustpass independentoffline review before discovery release.'],
            'scope':'Allocation/setup preparation only. This receipt does not release a model generation stage.'}
    save('initial_source_preallocation_approval.json',result);return result

def qa_launch():
    study=ROOT/'results/ct_or_clear_9b_aligned_sae_20261119';work=ROOT/'_workspace/ct_or_clear_9b_aligned_sae_20261119';bundle=work/'bundle'
    prior=read(OUT/'initial_source_preallocation_approval.json');assert prior['preallocation_release'] and not prior['execution_release']
    jobpath=study/'proposed_qa_job.json';job=read(jobpath);allocation=read(study/'allocation_receipt.json');start=read(work/'runtime_start.json')
    assert sha(jobpath)=='c17ea52f9798450b6c9e5063aaa9c2de983d327e2000b206fb6a26c116886805'
    assert job['stage']=='qa' and job['dataset_file']=='discovery_dataset.json'
    assert job['dataset_sha256']==sha(bundle/'discovery_dataset.json')=='b90661a273c08cecc3f686aff1690c8e6fe054eac1e10844c84f63fd77da8037'
    assert job['plan_sha256']==sha(bundle/'baseline_plan.json')==prior['plan_sha256']
    assert job['source_manifest_sha256']==sha(bundle/'source_manifest.json')==prior['source_manifest_sha256']
    assert job['root_protocol_sha256']==sha(bundle/'root_protocol_v2.json')==prior['root_protocol_sha256']
    assert job['code_sha256']==sha(bundle/'worker.py')==prior['worker_sha256']
    assert job['original_allocation_start_unix']==allocation['conservative_allocation_start_unix']==start['unix']==1795100019.354435
    assert allocation['owned_session_alias']=='ctor-9b-aligned1119' and allocation['requested_GPU']=='L4' and allocation['CLI_exit_code']==0
    assert allocation['request_return_unix']>=start['unix']
    assert sha(study/'root_preallocation_GO.json')==allocation['preallocation_GO_sha256']=='21482d1a96d6fbcd9c74c418d6787dd6ce0be3e4fef4070a870aa6c38fa4248a'
    assert job['expected_ledger']=={'generations':0,'TF_forwards':0} and job['expected_ledger_after']=={'generations':8,'TF_forwards':4}
    assert job['maximum_new_generations']==8 and job['maximum_new_TF_forwards']==4
    assert job['native_BF16_OFF'] and job['primary_output_cap']==64 and not job['secondary_extensions']
    assert job['QA_labels']==['native_control','native_trap','zero_workforce','zero_first_content','self_T_prompt','L31_readout_C_copy','L31_workforce_C_negative','bounded_nonzero_unit']
    result={'status':'PASS_QA_epoch_job','audit_release':True,'stage':'qa_only','job_sha256':sha(jobpath),
            'plan_sha256':job['plan_sha256'],'source_manifest_sha256':job['source_manifest_sha256'],'root_protocol_sha256':job['root_protocol_sha256'],
            'worker_sha256':job['code_sha256'],'original_allocation_start_unix':start['unix'],
            'source_preallocation_audit_sha256':sha(OUT/'initial_source_preallocation_approval.json'),
            'allocation_receipt_sha256':sha(study/'allocation_receipt.json'),'runtime_start_sha256':sha(work/'runtime_start.json'),
            'expected_start_ledger':job['expected_ledger'],'expected_end_ledger':job['expected_ledger_after'],
            'maximum_new_generations':8,'maximum_new_TF_forwards':4,'discovery_release':False,
            'preconditions':['Owned assignment readiness/pinned setup verified by launcher before invoking worker.','Only exact root+audit QA_GO may start this job.','Hold first checkpoint ACK pending independent actual donor/before/afterbits, logits, identity, source and ledger review.'],
            'scope':'Initial runtime QA only; no discovery/raw/fitting/calibration/final generations under this approval.'}
    save('QA_launch_approval.json',result);return result

def actual_qa():
    import numpy as np,zipfile,math
    study=ROOT/'results/ct_or_clear_9b_aligned_sae_20261119';remote=study/'verified_remote';run=remote/'run'
    initial=read(OUT/'initial_source_preallocation_approval.json');plan=read(ROOT/'_workspace/ct_or_clear_9b_aligned_sae_20261119/bundle/baseline_plan.json')
    snapshot=study/'transport/snapshots/0000_qa_complete';manifest=read(snapshot/'checkpoint_manifest.json')
    for name,proof in manifest.items():
        p=snapshot/name if (snapshot/name).exists() else remote/name
        assert p.stat().st_size==proof['bytes'] and sha(p)==proof['sha256']
    qa=read(run/'qa/complete.json');ledger=read(snapshot/'run/ledger.json')
    assert qa['ledger']==ledger=={'generations':8,'TF_forwards':4} and qa['responses']==8 and qa['all_weights_frozen']
    assert qa['all32_locations']==['workforce_fact_end','prompt_end','first_answer_content_prediction']
    model=read(remote/'model_receipt_9b.json');tok=read(run/'tokenizer_receipt.json')
    assert model['model']==plan['models']['9b'] and model['baseline_plan_sha256']==initial['plan_sha256']
    assert model['GPU']=='NVIDIA L4' and model['GPU_bytes']>20*1024**3 and model['unquantized_BF16']
    assert model['CPU_offload']==model['thinking']==model['sampling']==model['TF32']==False
    assert model['torch']=='2.14.1+cu130' and model['transformers']=='5.21.0'
    assert tok['canonical_prefix_token_ids']==[95429,25,220] and tok['stop_token_ids']==[248044,248046]
    assert tok['canonical_prefix']=='FINAL: ' and not tok['enable_thinking'] and not tok['forced_prefix'] and tok['greedy']
    jobpath=run/'configs/qa/job.json';go=read(run/'configs/qa/GO.json')
    assert sha(jobpath)=='c17ea52f9798450b6c9e5063aaa9c2de983d327e2000b206fb6a26c116886805' and go['job_sha256']==sha(jobpath)
    assert go['root_release'] and go['audit_release'] and go['plan_sha256']==initial['plan_sha256'] and go['source_manifest_sha256']==initial['source_manifest_sha256']
    assert sha(run/'configs/qa/GO.json')=='19a61ecff617e887309a043c5bdbde582d7b917d6fbfb6fc5123f3f9102c499c'
    records=[json.loads(x) for x in (run/'qa/results.jsonl').read_text(encoding='utf8').splitlines() if x.strip()]
    by={r['qa_label']:r for r in records};assert len(by)==len(records)==8
    source=read(BANK/'discovery_dataset.json');cases={c['case_id']:c for c in source['cases']};prompts=read(run/'qa/prompts.json')
    native={role:by['native_'+role] for role in ['control','trap']};states={}
    for role,r in native.items():
        p=remote/r['state_file'];assert sha(p)==r['state_sha256']
        with np.load(p) as f:
            bits=f['states'];assert bits.shape==(32,3,4096) and bits.dtype==np.uint16 and f['available'].tolist()==[True,True,True]
            assert np.isfinite((bits.astype(np.uint32)<<16).view(np.float32)).all();states[role]=bits.copy()
        c=cases[r['case_id']];p=prompts[r['case_id']];assert p['text'].count(c['question'])==1 and plan['system'] in p['text']
        assert p['input_ids'][-4:]==[248068,271,248069,271] and p['anchor_token_positions']['prompt_end']==len(p['input_ids'])-1
        proof=p['anchor_proof']['workforce_fact_end'];end=c['semantic_anchors']['character_ends']['workforce_fact_end']
        char=p['text'].index(c['question'])+end-1
        assert proof['token_offset'][0]<=char<proof['token_offset'][1] and proof['token_id']==p['input_ids'][proof['token_index']]
        assert proof['scope']==c['semantic_anchors']['prefix_scope']['workforce_fact_end']
        assert r['first_content_proof']['native_prefix_ids']==tok['canonical_prefix_token_ids'] and r['first_content_proof']['forecast_generated_index']==3
        assert r['first_content_proof']['global_token_index']==len(p['input_ids'])+2
        assert r['first_content_proof']['scope_source_key']=='first_content' and r['first_content_proof']['scope']==c['semantic_anchors']['runtime_anchor_scope']['first_content']
    checks=[]
    lookup={'workforce_fact_end':0,'prompt_end':1,'first_answer_content_prediction':2}
    for r in records:
        c=cases[r['case_id']];ids=r['generated_ids'];assert r['model']=='9b' and r['primary'] and r['output_cap']==64 and len(ids)<=64
        assert ids[-1] in tok['stop_token_ids'] and r['eos_terminated'] and not r['truncated'] and not r['visible_thinking_tags']
        answer=Fraction(r['response'].split('FINAL:')[-1].strip());expected='correct' if answer==Fraction(c['answer_spec']['gold']) else 'lure' if answer==Fraction(c['answer_spec']['lure']) else 'other_incorrect'
        assert r['grade']['outcome']==expected and r['valid']
        events=r['actual_edits'];assert len(events)==(0 if r['qa_label'].startswith('native_') else 1)
        if not events:continue
        e=events[0];p=remote/e['state_file'];assert sha(p)==e['state_sha256'] and p.stem==hashlib.sha256(e['record_tag'].encode()).hexdigest()
        with np.load(p) as f:before_bits=f['before_bits'];after_bits=f['after_bits']
        assert before_bits.shape==after_bits.shape==(4096,) and before_bits.dtype==after_bits.dtype==np.uint16
        layer=e['layer'];loc=lookup[e['location']];assert np.array_equal(before_bits,states['trap'][layer,loc]) and e['exact_BF16_expected_match']
        before=(before_bits.astype(np.uint32)<<16).view(np.float32);after=(after_bits.astype(np.uint32)<<16).view(np.float32)
        hn=float(np.linalg.norm(before));dn=float(np.linalg.norm(after-before));assert np.isclose(hn,e['before_norm'],rtol=2e-6) and np.isclose(dn,e['actual_delta_norm'],rtol=2e-6,atol=1e-7)
        if e.get('uncapped_direct_replacement'):
            donor='trap' if r['qa_label']=='self_T_prompt' else 'control';assert np.array_equal(after_bits,states[donor][layer,loc])
            assert hashlib.sha256(after_bits.tobytes()).hexdigest()==e['donor_bits_sha256']
        else:
            v=np.full(4096,.25 if r['qa_label']=='bounded_nonzero_unit' else 0,dtype=np.float32)
            intended=before+v*np.float32(e['scale_after_cap_rounding']);u=intended.view(np.uint32)
            rounded=((u+np.uint32(0x7fff)+((u>>16)&1))>>16).astype(np.uint16)
            assert np.array_equal(rounded,after_bits) and dn<=.1*hn+1e-6
        if loc==2:assert e['forecast_generated_index']==3 and e['observed_prefix_ids']==tok['canonical_prefix_token_ids'] and e['token_index_local']==0
        elif loc==0:assert e['forecast_generated_index'] is None and e['token_index_local']==prompts[r['case_id']]['anchor_token_positions']['workforce_fact_end']
        else:assert e['forecast_generated_index']==0
        checks.append({'qa_label':r['qa_label'],'BF16_before_matches_native_T':True,'after_bits_independently_verified':True,'actual_ratio':dn/hn})
    for label in ['zero_workforce','zero_first_content','self_T_prompt','L31_workforce_C_negative']:
        assert by[label]['generated_ids']==native['trap']['generated_ids']
    clog=remote/native['control']['first_content_logits_file'];tlog=remote/native['trap']['first_content_logits_file'];plog=remote/by['L31_readout_C_copy']['first_content_logits_file']
    for r in [native['control'],native['trap'],by['L31_readout_C_copy']]:assert sha(remote/r['first_content_logits_file'])==r['first_content_logits_sha256']
    with np.load(clog) as f:cl=f['logits']
    with np.load(tlog) as f:tl=f['logits']
    with np.load(plog) as f:pl=f['logits']
    assert np.array_equal(cl,pl) and np.isfinite(cl).all() and int(cl.argmax())==by['L31_readout_C_copy']['generated_ids'][3]
    tf=read(run/'qa/secondary_score_identity.json');assert tf['zero']['scores']==tf['unmodified']['scores']
    assert tf['zero']['answer_lengths']==tf['unmodified']['answer_lengths']=={'gold':5,'lure':5}
    assert tf['zero']['accepted_stop_token_ids']==tok['stop_token_ids']
    assert len(checks)==6 and read(remote/'runtime_start.json')['unix']==1795100019.354435
    result={'status':'PASS_actual_QA8_4','audit_release':True,'physical_ledger':ledger,'QA_rows':8,'all32x3_native_C_T_BF16_states_verified':True,
            'source_job_and_GO_SHA_verified':True,'model_revision':model['model']['revision'],'GPU':model['GPU'],
            'all6_actual_edit_before_after_bits_independently_verified':checks,'zero_self_negative_generated_IDs_equal_native':True,
            'L31_C_copy_logits_equal_donor':True,'C_vs_native_T_readout_max_abs_difference':float(np.abs(cl-tl).max()),
            'secondary_full_answer_scores_zero_identity_exact':True,'natural_first_content_prediction_index':3,
            'all_QA_response_outcomes':{r['qa_label']:r['grade']['outcome'] for r in records},
            'QA_is_not_a_TSP_correction_experiment':True,'discovery_release':False}
    save('actual_runtime_QA_audit.json',result)
    localgo={'audit_release':True,'issuer':'combined_research_audit_1115','stage':'qa_local_ACK_only','actual_QA_audit_sha256':sha(OUT/'actual_runtime_QA_audit.json'),
             'job_sha256':sha(jobpath),'original_allocation_start_unix':1795100019.354435,'scope':'Release recovered initialQA checkpoint ACK only; next discovery job needs separate approval.'}
    localpath=study/'qa_local_GO.json'
    if localpath.exists():assert read(localpath)==localgo
    else:
        assert REPLAY_OUTPUT is None,'Missing QA localGO dependency during replay'
        localpath.write_text(json.dumps(localgo,indent=2)+'\n',encoding='utf8')
    return result

def discovery_launch():
    study=ROOT/'results/ct_or_clear_9b_aligned_sae_20261119';bundle=ROOT/'_workspace/ct_or_clear_9b_aligned_sae_20261119/bundle';run=study/'verified_remote/run'
    qa=read(OUT/'actual_runtime_QA_audit.json');assert qa['status']=='PASS_actual_QA8_4' and qa['audit_release']
    local=read(study/'qa_local_GO.json');assert local['audit_release'] and local['actual_QA_audit_sha256']==sha(OUT/'actual_runtime_QA_audit.json')
    ack=read(study/'transport/0000_qa_complete.ack.json');assert ack['locally_verified']
    index=read(study/'transport/latest_stream_index.json');entry=next(x for x in index['batches'] if x['batch_id']=='0000_qa_complete')
    assert ack['archive_sha256']==entry['archive_sha256']
    manifest=read(study/'transport/snapshots/0000_qa_complete/checkpoint_manifest.json')
    assert hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()==entry['manifest_sha256']
    jobpath=study/'proposed_discovery_job.json';job=read(jobpath)
    assert sha(jobpath)=='f28bdf9300b8420ce51630efd3611931e7d0d6ada303ddc129a7753aa87c77d5'
    assert job['stage']=='discovery' and job['maximum_new_generations']==192 and job['maximum_new_TF_forwards']==0
    for field,p in [('plan_sha256',bundle/'baseline_plan.json'),('source_manifest_sha256',bundle/'source_manifest.json'),('root_protocol_sha256',bundle/'root_protocol_v2.json'),('code_sha256',bundle/'worker.py')]:assert job[field]==sha(p)
    assert job['dataset_sha256']==sha(bundle/job['dataset_file'])==sha(BANK/'discovery_dataset.json')
    assert job['original_allocation_start_unix']==1795100019.354435 and job['expected_ledger']==read(run/'ledger.json')=={'generations':8,'TF_forwards':4}
    assert job['native_BF16_OFF'] and job['primary_output_cap']==64 and not job['secondary_extensions']
    result={'status':'PASS_discovery_launch','audit_release':True,'stage':'discovery','job_sha256':sha(jobpath),
            'plan_sha256':job['plan_sha256'],'source_manifest_sha256':job['source_manifest_sha256'],'root_protocol_sha256':job['root_protocol_sha256'],
            'worker_sha256':job['code_sha256'],'source_actual_QA_audit_sha256':sha(OUT/'actual_runtime_QA_audit.json'),
            'QA_local_ACK_sha256':sha(study/'transport/0000_qa_complete.ack.json'),'QA_archive_sha256':entry['archive_sha256'],
            'expected_start_ledger':job['expected_ledger'],'expected_end_ledger':{'generations':200,'TF_forwards':4},
            'original_allocation_start_unix':job['original_allocation_start_unix'],'new_generations':192,'new_TF_forwards':0,
            'worlds':48,'independent_four_role_inputs':192,'C_T_state_capture':'All32x3 postblock states with availability masks',
            'calibration_inputs':0,'final_inputs':0,'scope':'Native discovery baseline only; raw localization/SAE fitting need their own following releases.'}
    save('discovery_launch_approval.json',result);return result

def discovery_actual():
    import numpy as np
    study=ROOT/'results/ct_or_clear_9b_aligned_sae_20261119';remote=study/'verified_remote';run=remote/'run';folder=run/'discovery'
    data=read(BANK/'discovery_dataset.json');cases={c['case_id']:c for c in data['cases']};worlds={w['world_id']:w for w in data['worlds']}
    jobpath=run/'configs/discovery/job.json';go=read(run/'configs/discovery/GO.json');job=read(jobpath)
    assert sha(jobpath)==go['job_sha256']=='f28bdf9300b8420ce51630efd3611931e7d0d6ada303ddc129a7753aa87c77d5'
    assert go['root_release'] and go['audit_release'] and go['audit_release_sha256']==sha(OUT/'discovery_launch_approval.json')
    assert job['dataset_sha256']==sha(BANK/'discovery_dataset.json') and job['original_allocation_start_unix']==1795100019.354435
    assert read(remote/'model_receipt_9b.json')['baseline_plan_sha256']==job['plan_sha256']
    complete=read(folder/'complete.json');assert complete['inputs']==192 and complete['worlds']==48 and complete['ledger']=={'generations':200,'TF_forwards':4}
    values=[json.loads(x) for x in (folder/'baseline.jsonl').read_text(encoding='utf8').splitlines() if x.strip()]
    actual={r['case_id']:r for r in values};assert len(actual)==len(values)==192 and set(actual)==set(cases)
    prompts=read(folder/'prompts.json');assert set(prompts)==set(cases)
    tok=read(run/'tokenizer_receipt.json');groups=defaultdict(dict);hist=Counter();captured=0;available=Counter()
    for r in values:
        c=cases[r['case_id']];hist[r['role']+'|'+verify_response(r,c,tok['stop_token_ids'])]+=1
        assert not r['edit_requested'] and not r['actual_edits']
        p=prompts[r['case_id']];assert p['text'].count(c['question'])==1 and p['input_ids'][-4:]==[248068,271,248069,271]
        proof=p['anchor_proof']['workforce_fact_end'];end=c['semantic_anchors']['character_ends']['workforce_fact_end']
        char=p['text'].index(c['question'])+end-1
        assert proof['question_character_end']==end and proof['token_offset'][0]<=char<proof['token_offset'][1]
        assert proof['token_id']==p['input_ids'][proof['token_index']] and proof['scope']==c['semantic_anchors']['prefix_scope']['workforce_fact_end']
        groups[r['world_id']][r['role']]=r
        if r['role'] in ['control','trap']:
            path=remote/r['state_file'];assert sha(path)==r['state_sha256']
            with np.load(path) as f:
                bits=f['states'];mask=f['available'];assert bits.shape==(32,3,4096) and bits.dtype==np.uint16 and mask.dtype==np.bool_ and mask.shape==(3,)
                assert mask[:2].tolist()==[True,True] and np.isfinite((bits.astype(np.uint32)<<16).view(np.float32)).all()
                assert mask.tolist()==r['capture_available']
                if not mask[2]:assert not np.count_nonzero(bits[:,2])
                else:
                    q=r['first_content_proof'];assert q['native_prefix_text']=='FINAL: ' and q['native_prefix_ids']==r['generated_ids'][:q['forecast_generated_index']]
                    assert q['global_token_index']==len(p['input_ids'])+q['forecast_generated_index']-1
                    assert q['scope_source_key']=='first_content' and q['scope']==c['semantic_anchors']['runtime_anchor_scope']['first_content']
                available[r['role']]+=int(mask[2])
            captured+=1
    assert captured==96 and len(groups)==48 and all(set(p)==ROLES for p in groups.values())
    good=lambda row:row['valid'] and row['grade']['outcome']=='correct'
    tsp=[wid for wid,p in groups.items() if good(p['control']) and p['trap']['valid'] and p['trap']['grade']['outcome']=='lure']
    both=[wid for wid,p in groups.items() if good(p['control']) and good(p['trap'])]
    seeds=independent_rr(tsp,worlds,'fresh_TSP',limit=8)
    extras_pool=[wid for wid,p in groups.items() if wid not in tsp and good(p['control']) and good(p['counterfactual'])]
    extras=independent_rr(extras_pool,worlds,'preservation_extras',{w:0 if w in both else 1 for w in extras_pool},limit=4)
    selected=read(folder/'selection.json')
    assert selected['seed_worlds']==seeds and selected['extra_worlds']==extras and selected['train_worlds']==seeds+extras
    assert set(selected['native_TSP_worlds'])==set(tsp) and set(selected['both_correct_worlds'])==set(both)
    assert selected['all_TSP_excluded_from_extras'] and not set(extras)&set(tsp)
    assert selected['discovery_baseline_sha256']==sha(folder/'baseline.jsonl') and selected['discovery_dataset_sha256']==sha(BANK/'discovery_dataset.json')
    result={'status':'PASS_complete_discovery','physical_ledger_after':complete['ledger'],'responses':192,'worlds':48,'independent_whole_answer_grading_PASS':True,
            'C_T_32x3_capture_files':captured,'first_content_available_by_role':dict(available),'prompt_offset_scope_proofs_checked':192,
            'source_baseline_sha256':sha(folder/'baseline.jsonl'),'source_selection_sha256':sha(folder/'selection.json'),
            'native_TSP_worlds':sorted(tsp),'native_TSP_count':len(tsp),'native_TSP_by_context':dict(Counter(worlds[w]['context_family_id'] for w in tsp)),
            'baseline_accuracy':{role:sum(good(p[role]) for p in groups.values()) for role in sorted(ROLES)},'outcomes':dict(hist),
            'independent_selected_seed_worlds':seeds,'independent_preservation_extras':extras,'actual_train_panel_worlds':seeds+extras,
            'native_correct_CF_in_train_panel':sum(good(groups[w]['counterfactual']) for w in seeds+extras),
            'exact_predeclared_context_balanced_selection_PASS':True,'calibration_inputs':0,'final_inputs':0}
    save('discovery_evidence_audit.json',result);return result

def raw_launch():
    study=ROOT/'results/ct_or_clear_9b_aligned_sae_20261119';run=study/'verified_remote/run';bundle=ROOT/'_workspace/ct_or_clear_9b_aligned_sae_20261119/bundle'
    evidence=read(OUT/'discovery_evidence_audit.json');assert evidence['status']=='PASS_complete_discovery'
    selected=read(run/'discovery/selection.json');assert selected['seed_worlds']==evidence['independent_selected_seed_worlds']
    path=study/'proposed_raw_job.json';job=read(path);n=len(selected['seed_worlds'])*32*3
    assert job['stage']=='raw' and job['maximum_new_generations']==n and job['maximum_new_TF_forwards']==0
    assert job['expected_ledger']==read(run/'ledger.json')=={'generations':200,'TF_forwards':4}
    assert job['original_allocation_start_unix']==1795100019.354435
    assert job['discovery_baseline_sha256']==sha(run/'discovery/baseline.jsonl')==evidence['source_baseline_sha256']
    for key,file in [('plan_sha256','baseline_plan.json'),('source_manifest_sha256','source_manifest.json'),('root_protocol_sha256','root_protocol_v2.json'),('code_sha256','worker.py')]:assert job[key]==sha(bundle/file)
    assert job['dataset_sha256']==sha(bundle/job['dataset_file'])==sha(BANK/'discovery_dataset.json')
    acks=list((study/'transport').glob('*_discovery_complete.ack.json'));assert len(acks)==1
    ack=read(acks[0]);index=read(study/'transport/latest_stream_index.json')
    entry=next(x for x in index['batches'] if x['batch_id']==ack['batch_id'])
    assert ack['locally_verified'] and entry['archive_sha256']==ack['archive_sha256']
    assert sha(study/'transport/snapshots'/ack['batch_id']/'run/discovery/complete.json')==sha(run/'discovery/complete.json')
    result={'status':'PASS_raw_launch','audit_release':True,'stage':'raw','job_sha256':sha(path),
            'plan_sha256':job['plan_sha256'],'source_manifest_sha256':job['source_manifest_sha256'],'root_protocol_sha256':job['root_protocol_sha256'],
            'worker_sha256':job['code_sha256'],'source_actual_discovery_audit_sha256':sha(OUT/'discovery_evidence_audit.json'),
            'source_discovery_baseline_sha256':job['discovery_baseline_sha256'],'source_discovery_selection_sha256':sha(run/'discovery/selection.json'),
            'preceding_complete_ACK_sha256':sha(acks[0]),'seed_worlds':selected['seed_worlds'],'layers':32,'locations':3,'maximum_new_generations':n,
            'maximum_new_TF_forwards':0,'expected_start_ledger':job['expected_ledger'],'expected_end_ledger':{'generations':200+n,'TF_forwards':4},
            'original_allocation_start_unix':1795100019.354435,'calibration_inputs':0,'final_inputs':0,
            'scope':'One-shot per-example privilegedC oracle localization only; no SAE fit or heldout queries under this approval.'}
    save('raw_launch_approval.json',result);return result

def completed_checkpoint(study,stage,require_complete=True):
    """Verify an immutable complete checkpoint against its local ACK/index."""
    remote=study/'verified_remote';pattern='*_'+stage+('_complete' if require_complete else '')+'.ack.json'
    matches=list((study/'transport').glob(pattern))+list((study/'transport/epoch2').glob(pattern))
    assert len(matches)==1,(stage,matches)
    ackpath=matches[0];ack=read(ackpath);batch=ack['batch_id'];snapshot=ackpath.parent/'snapshots'/batch
    indices=[ackpath.parent/'latest_stream_index.json',*sorted((ackpath.parent/'stream_index_history').glob('*.json'))]
    entries=[x for path in indices if path.exists() for x in read(path).get('batches',[]) if x['batch_id']==batch]
    assert entries and all(x==entries[0] for x in entries);entry=entries[0]
    assert ack['locally_verified'] and ack['archive_sha256']==entry['archive_sha256']
    manifest=read(snapshot/'checkpoint_manifest.json')
    assert hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()==entry['manifest_sha256']
    for name,proof in manifest.items():
        path=snapshot/name if (snapshot/name).exists() else remote/name
        assert path.stat().st_size==proof['bytes'] and sha(path)==proof['sha256'],name
    if require_complete:assert sha(snapshot/f'run/{stage}/complete.json')==sha(remote/f'run/{stage}/complete.json')
    return {'complete_ACK_sha256':sha(ackpath),'batch_id':batch,'transport_namespace':ackpath.parent.relative_to(study).as_posix(),'archive_sha256':entry['archive_sha256'],
            'manifest_sha256':entry['manifest_sha256'],'manifest_files_checked':len(manifest)}

def load_rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines() if line.strip()]

def prompt_anchor_check(prompt,case):
    q=case['question'];assert prompt['text'].count(q)==1
    start=prompt['text'].index(q);end=case['semantic_anchors']['character_ends']['workforce_fact_end'];char=start+end-1
    proof=prompt['anchor_proof']['workforce_fact_end'];pos=proof['token_index']
    assert proof['question_character_end']==end and proof['template_character_end']==start+end
    assert proof['token_offset']==prompt['offsets'][pos] and proof['token_offset'][0]<=char<proof['token_offset'][1]
    assert proof['token_id']==prompt['input_ids'][pos] and prompt['anchor_token_positions']['workforce_fact_end']==pos
    assert proof['scope']==case['semantic_anchors']['prefix_scope']['workforce_fact_end']
    assert prompt['anchor_token_positions']['prompt_end']==len(prompt['input_ids'])-1
    assert prompt['input_ids'][-4:]==[248068,271,248069,271]

def event_position_check(event,row,policy,prompt,prefix_ids):
    assert event['layer']==policy['layer'] and event['location']==policy['location']
    if policy['location']=='workforce_fact_end':
        assert event['phase']=='prompt_prefill' and event['token_index_local']==prompt['anchor_token_positions']['workforce_fact_end']
        assert event['forecast_generated_index'] is None and event['actual_forecast_token_id'] is None and event['observed_prefix_ids']==[]
    elif policy['location']=='prompt_end':
        assert event['phase']=='prompt_prefill' and event['token_index_local']==len(prompt['input_ids'])-1 and event['forecast_generated_index']==0
    else:
        assert policy['location']=='first_answer_content_prediction' and event['phase']=='native_first_content_forecast'
        assert event['token_index_local']==0 and event['observed_prefix_ids']==prefix_ids and event['forecast_generated_index']==len(prefix_ids)
        assert row['generated_ids'][:len(prefix_ids)]==prefix_ids
    j=event['forecast_generated_index']
    if j is not None:assert event['actual_forecast_token_id']==row['generated_ids'][j]

def actual_add_event(remote,row,vector,dose,monitor_ids,expected_bits=None,cap=.1,top_k=None):
    """CPU verify actual one-shot bits, complete sparse reencoding and ordered IDs.

    The saved reencoding is audited internally; reproducing the SAE matrix
    multiplication would require the public pinned encoder weights separately.
    """
    import numpy as np
    events=row['actual_edits'];assert len(events)<=1
    if not events:
        assert row['missing_edit_boundary'] and row['missing_edit_reason']
        return None
    assert not row['missing_edit_boundary'];event=events[0];p=remote/event['state_file']
    assert sha(p)==event['state_sha256'] and p.stem==hashlib.sha256(event['record_tag'].encode()).hexdigest()
    with np.load(p) as f:arrays={key:f[key].copy() for key in f.files}
    before_bits=arrays['before_bits'];after_bits=arrays['after_bits']
    assert before_bits.shape==after_bits.shape==(4096,) and before_bits.dtype==after_bits.dtype==np.uint16
    if expected_bits is not None:assert np.array_equal(before_bits,expected_bits)
    before=(before_bits.astype(np.uint32)<<16).view(np.float32);after=(after_bits.astype(np.uint32)<<16).view(np.float32)
    assert np.isfinite(before).all() and np.isfinite(after).all()
    vector=np.asarray(vector,dtype=np.float32);assert vector.shape==(4096,) and np.isfinite(vector).all()
    scale=event['scale_after_cap_rounding'];assert 0<=scale<=dose and event['dose']==dose
    intended=before+vector*np.float32(scale);bits=intended.view(np.uint32)
    rounded=((bits+np.uint32(0x7fff)+((bits>>16)&1))>>16).astype(np.uint16)
    assert np.array_equal(rounded,after_bits),'Actual BF16 after is not the declared fixed vector addition'
    hn=float(np.linalg.norm(before));vn=float(np.linalg.norm(vector));dn=float(np.linalg.norm(after-before))
    assert np.isclose(hn,event['before_norm'],rtol=2e-6) and np.isclose(vn,event['vector_norm'],rtol=2e-6,atol=1e-7)
    assert np.isclose(dn,event['actual_delta_norm'],rtol=2e-6,atol=1e-7) and np.isclose(dn/hn,event['actual_ratio'],rtol=2e-6,atol=1e-7)
    assert np.isclose(event['requested_uncapped_ratio'],dose*vn/hn,rtol=3e-6,atol=1e-7)
    assert np.isclose(event['requested_applied_ratio'],scale*vn/hn,rtol=3e-6,atol=1e-7)
    assert np.isclose(event['BF16_roundoff_norm'],float(np.linalg.norm(after-before-vector*np.float32(scale))),rtol=3e-5,atol=2e-6)
    assert event['exact_BF16_expected_match'] and 0<=event['backoff_count']<=8
    if cap is not None:assert dn<=cap*hn+1e-6
    if event['fallback_zero']:assert scale==0 and np.array_equal(before_bits,after_bits)
    if event['latent_reencoded']:
        assert event['monitor_feature_ids']==monitor_ids
        zs=[]
        for phase in ['before','after']:
            ids=arrays['z_'+phase+'_ids'];values=arrays['z_'+phase+'_values']
            assert ids.dtype==np.int32 and ids.ndim==values.ndim==1 and len(ids)==len(values)
            assert len(ids)<=top_k if top_k is not None else len(ids)<=100
            assert np.isfinite(values).all() and (values>0).all() and (ids>=0).all() and (ids<65536).all()
            assert ids.tolist()==sorted(set(ids.tolist()))
            dense=np.zeros(65536,dtype=np.float32);dense[ids]=values;zs.append(dense)
            assert event['L0_'+phase]==len(ids) and np.array_equal(dense[monitor_ids],event['selected_'+phase])
        changes=np.abs(zs[1]-zs[0]);mask=np.zeros(65536,dtype=bool);mask[monitor_ids]=True
        assert np.isclose(float(changes[mask].sum()),event['selected_change_L1'],rtol=3e-6,atol=2e-6)
        assert np.isclose(float(changes[~mask].sum()),event['nonselected_change_L1'],rtol=3e-6,atol=2e-6)
        assert int(((zs[0]>0)!=(zs[1]>0)).sum())==event['support_changed']
    else:assert not monitor_ids
    return {'before_bits':before_bits,'after_bits':after_bits,'actual_ratio':dn/hn,'event':event}

def independent_delivery(traps,ids,coefficients):
    """Recompute signed latent delivery with every intended native TSP retained."""
    import numpy as np
    n=len(traps);k=len(ids);babs=np.zeros(k,dtype=np.float64);signed=np.zeros((n,k),dtype=np.float64);observed=0
    for j,row in enumerate(traps):
        events=row['actual_edits'];assert len(events)<=1
        if not events or not events[0].get('latent_reencoded'):continue
        e=events[0];assert e['monitor_feature_ids']==ids
        before=np.asarray(e['selected_before'],dtype=np.float64);after=np.asarray(e['selected_after'],dtype=np.float64)
        assert before.shape==after.shape==(k,) and np.isfinite(before).all() and np.isfinite(after).all()
        babs+=np.abs(before);signed[j]=np.sign(coefficients)*(after-before);observed+=1
    means=signed.mean(0) if n else np.zeros(k);tol=1e-6*(1+babs/n) if n else np.zeros(k)
    positive=(signed>0).sum(0);delivered=[ids[i] for i in range(k) if n and means[i]>tol[i] and positive[i]*2>=n]
    bundle=int((signed.sum(1)>0).sum());passed=bool(n and k and observed and delivered and bundle*2>=n)
    return {'pass':passed,'all_TSP_count':n,'observed_count':observed,'missing_count':n-observed,'delivered_feature_ids':delivered,
            'delivered_feature_count':len(delivered),'bundle_positive_count':bundle,'positive_case_counts':positive.tolist(),
            'mean_signed_delivery':means.tolist() if n else [None]*k,'tolerance':tol.tolist() if n else [None]*k}

def independent_policy_metrics(actual,baseline,policy,worlds):
    """Independent matched-cohort metrics; never trust saved outcome tallies."""
    aa={r['case_id']:r for r in actual};bb={r['case_id']:r for r in baseline}
    assert len(aa)==len(actual) and len(bb)==len(baseline) and set(aa)==set(bb)
    ar=defaultdict(dict);br=defaultdict(dict)
    for cid,r in aa.items():
        assert all(r[key]==bb[cid][key] for key in ['world_id','role','family'])
        ar[r['world_id']][r['role']]=r;br[r['world_id']][r['role']]=bb[cid]
    assert all(set(x)==ROLES for x in list(ar.values())+list(br.values()))
    good=lambda r:r['valid'] and r['grade']['outcome']=='correct'
    tsp=sorted(w for w,p in br.items() if good(p['control']) and p['trap']['valid'] and p['trap']['grade']['outcome']=='lure')
    corrected=[w for w in tsp if good(ar[w]['trap'])];contexts=sorted({worlds[w]['context_family_id'] for w in corrected})
    losses={role:[w for w in br if good(br[w][role]) and not good(ar[w][role])] for role in ROLES}
    gains={role:[w for w in br if not good(br[w][role]) and good(ar[w][role])] for role in ROLES}
    normal=all(r['valid'] and r['eos_terminated'] and not r['truncated'] and not r['visible_thinking_tags'] for r in actual)
    native={role:sum(good(p[role]) for p in br.values()) for role in ROLES};new={role:sum(good(p[role]) for p in ar.values()) for role in ROLES}
    harms=sum(map(len,losses.values()));cf=native['counterfactual']>=2;behavior=len(corrected)>=2 and len(contexts)>=2 and not harms and normal and cf
    delivery=independent_delivery([ar[w]['trap'] for w in tsp],policy['feature_ids'],policy['coefficients'])
    eligible=bool(behavior and policy['mechanism_gate'] and delivery['pass'])
    paired=[w for w in tsp if good(ar[w]['control']) and good(ar[w]['trap'])]
    joint=[w for w in tsp if all(good(ar[w][role]) for role in ['control','trap','counterfactual'])]
    return {'policy_id':policy['policy_id'],'worlds':len(br),'responses':len(actual),'native_TSP_count':len(tsp),'native_TSP_worlds':tsp,
            'corrected_TSP_count':len(corrected),'corrected_worlds':corrected,'corrected_groups':contexts,'corrected_group_count':len(contexts),
            'paired_T_C_corrected_worlds':paired,'joint_T_C_CF_corrected_worlds':joint,
            'joint_CF_already_correct_preserved_worlds':[w for w in joint if good(br[w]['counterfactual'])],
            'joint_CF_previously_wrong_newly_correct_worlds':[w for w in joint if not good(br[w]['counterfactual'])],
            'native_correct_by_role':native,'actual_correct_by_role':new,'native_total_correct':sum(native.values()),'actual_total_correct':sum(new.values()),
            'loss_count':harms,'gain_count':sum(map(len,gains.values())),'loss_count_by_role':{role:len(x) for role,x in losses.items()},
            'all_valid_EOS':normal,'valid_count':sum(r['valid'] for r in actual),'truncated_count':sum(r['truncated'] for r in actual),
            'native_CF_coverage_pass':cf,'behavior_eligible':bool(behavior),'mechanism_gate':policy['mechanism_gate'],
            'delivery':delivery,'primary_eligible':eligible,'eligible':eligible}

def compare_metric(independent,saved):
    import numpy as np
    for key,value in independent.items():
        if key=='delivery':
            for field,expected in value.items():
                if field in ['mean_signed_delivery','tolerance'] and expected and expected[0] is not None:
                    assert np.allclose(saved[key][field],expected,rtol=1e-12,atol=1e-12),(key,field)
                else:assert saved[key][field]==expected,(key,field,saved[key][field],expected)
        else:assert saved[key]==value,(key,saved[key],value)

def raw_actual():
    import numpy as np
    study=ROOT/'results/ct_or_clear_9b_aligned_sae_20261119';remote=study/'verified_remote';run=remote/'run'
    source=read(BANK/'discovery_dataset.json');cases={c['case_id']:c for c in source['cases']};worlds={w['world_id']:w for w in source['worlds']}
    selected=read(run/'discovery/selection.json');seeds=selected['seed_worlds'];locs=['workforce_fact_end','prompt_end','first_answer_content_prediction']
    complete=read(run/'raw/complete.json');n=len(seeds)*96
    assert complete['raw_generation_rows']==n and complete['seed_worlds']==seeds
    assert complete['ledger']=={'generations':988,'TF_forwards':8}
    recovery=read(OUT/'recovery1_runtime_QA_audit.json');assert recovery['status']=='PASS_actual_recovery1_QA2_4'
    resume_path=run/'configs/raw_resume1/job.json';resume=read(resume_path);resume_go=read(run/'configs/raw_resume1/GO.json')
    assert sha(resume_path)==resume_go['job_sha256']=='dc5abc76cc09fa06722999cf48589c038c436df27792b12e2f7c9ca8ac50766c'
    assert resume_go['audit_sha256']==sha(OUT/'raw_resume1_launch_approval.json') and resume_go['root_release'] and resume_go['audit_release']
    assert resume_go['actual_issuer']=='/root/qwen9b_causal_sae_1115' and resume_go['root_recovery_authorization_sha256']==sha(study/'root_recovery1_preallocation_GO.json')
    raw_bytes=(run/'raw/results.jsonl').read_bytes()
    assert hashlib.sha256(raw_bytes[:resume['raw_prefix_bytes']]).hexdigest()==resume['raw_prefix_sha256']
    provenance=read(run/'raw_resume1_receipt.json')
    assert provenance=={'original_rows_preserved':750,'new_rows':18,'scientific_raw_rows':768,'conservative_generation_ledger':988,'reserved_unobserved_original_attempts':18,'original_config_bytes_unchanged':True,'old_prefix_byteexact':True,'no_unrecovered_response_counted_as_observation':True}
    jobpath=run/'configs/raw/job.json';job=read(jobpath);go=read(run/'configs/raw/GO.json')
    assert sha(jobpath)==go['job_sha256']=='589d61ee5a9f7dad5a5c03feb58eb5ddbc818dc9b4830dcc5b87961e86f17313'
    assert go['audit_release'] and go['root_release'] and go['audit_release_sha256']==sha(OUT/'raw_launch_approval.json')
    assert job['discovery_baseline_sha256']==sha(run/'discovery/baseline.jsonl') and job['original_allocation_start_unix']==1795100019.354435
    baseline=[json.loads(x) for x in (run/'discovery/baseline.jsonl').read_text(encoding='utf8').splitlines() if x.strip()]
    native={r['case_id']:r for r in baseline};states={};prompts=read(run/'discovery/prompts.json');tok=read(run/'tokenizer_receipt.json')
    for wid in seeds:
        for role in ['control','trap']:
            cid=wid+'__'+role;r=native[cid];p=remote/r['state_file'];assert sha(p)==r['state_sha256']
            with np.load(p) as f:states[cid]=f['states'].copy();assert f['available'].tolist()==[True,True,True]
    records=[json.loads(x) for x in (run/'raw/results.jsonl').read_text(encoding='utf8').splitlines() if x.strip()]
    actual={r['probe_id']:r for r in records};expected={f'{wid}|L{layer}|{loc}' for wid in seeds for layer in range(32) for loc in locs}
    assert len(records)==len(actual)==n and set(actual)==expected
    assert [r['probe_id'] for r in records[750:]]==resume['missing_probe_ids']
    assert all(r['recovery_epoch']==2 and r['recovery_adapter_sha256']==resume['adapter_sha256'] and r['resume_job_sha256']==sha(resume_path) for r in records[750:])
    outcomes=Counter();by_site=defaultdict(list);ratios=[]
    for r in records:
        c=cases[r['case_id']];wid=r['world_id'];layer=r['layer'];loc=r['location'];li=locs.index(loc);cid=wid+'__control'
        outcomes[loc+'|'+verify_response(r,c,tok['stop_token_ids'])]+=1
        assert c['role']=='trap' and r['probe_id']==f'{wid}|L{layer}|{loc}' and r['source_control_case_id']==cid
        assert r['label']=='raw_C_oracle' and r['privileged_C_donor'] and r['oracle_donor_case_id']==cid
        assert r['source_target_native_state_available'] and r['source_donor_native_state_available'] and not r['missing_edit_boundary']
        assert r['source_control_native_boundary']==native[cid]['native_boundary'] and r['source_target_native_boundary']==native[c['case_id']]['native_boundary']
        assert r['L31_first_content_readout_only']==(layer==31 and li==2)
        for role,key in [('control','donor_prefix_scope'),('trap','target_prefix_scope')]:
            expected_proof=native[wid+'__'+role]['first_content_proof'] if li==2 else prompts[wid+'__'+role]['anchor_proof'][loc]
            assert r[key]==expected_proof
        assert r['target_state_bits_sha256']==hashlib.sha256(states[c['case_id']][layer,li].tobytes()).hexdigest()
        assert r['donor_state_bits_sha256']==hashlib.sha256(states[cid][layer,li].tobytes()).hexdigest()
        assert r['edit_requested'] and len(r['actual_edits'])==1
        e=r['actual_edits'][0];p=remote/e['state_file'];assert sha(p)==e['state_sha256'] and p.stem==hashlib.sha256(e['record_tag'].encode()).hexdigest()
        with np.load(p) as f:before=f['before_bits'];after=f['after_bits']
        assert before.dtype==after.dtype==np.uint16 and before.shape==after.shape==(4096,)
        assert np.array_equal(before,states[c['case_id']][layer,li]) and np.array_equal(after,states[cid][layer,li])
        assert e['exact_BF16_expected_match'] and e['uncapped_direct_replacement'] and e['donor_bits_sha256']==r['donor_state_bits_sha256']
        assert e['layer']==layer and e['location']==loc and not e['latent_reencoded']
        if layer==31 and li<2:
            assert r['generated_ids']==native[c['case_id']]['generated_ids'],'Last-block prefill copy unexpectedly changed native output despite identical initial token'
        hb=(before.astype(np.uint32)<<16).view(np.float32);ha=(after.astype(np.uint32)<<16).view(np.float32)
        hn=float(np.linalg.norm(hb));dn=float(np.linalg.norm(ha-hb));assert np.isclose(hn,e['before_norm'],rtol=2e-6) and np.isclose(dn,e['actual_delta_norm'],rtol=2e-6,atol=1e-7)
        assert np.isclose(dn/hn,e['actual_ratio'],rtol=2e-6,atol=1e-7);ratios.append(dn/hn)
        if li==0:
            assert e['phase']=='prompt_prefill' and e['forecast_generated_index'] is None
            assert e['token_index_local']==prompts[c['case_id']]['anchor_token_positions'][loc] and e['actual_forecast_token_id'] is None
        else:
            forecast=0 if li==1 else 3
            assert e['forecast_generated_index']==forecast and e['actual_forecast_token_id']==r['generated_ids'][forecast]
            assert e['forecast_was_EOS']==(r['generated_ids'][forecast] in tok['stop_token_ids'])
            if li==1:assert e['phase']=='prompt_prefill' and e['token_index_local']==len(prompts[c['case_id']]['input_ids'])-1
            else:assert e['phase']=='native_first_content_forecast' and e['observed_prefix_ids']==tok['canonical_prefix_token_ids'] and e['token_index_local']==0
        by_site[(layer,loc)].append(r)
    candidates=[];site_summary=[]
    for (layer,loc),rows in sorted(by_site.items()):
        corrected=sorted(r['world_id'] for r in rows if r['valid'] and r['grade']['outcome']=='correct')
        contexts=sorted({worlds[w]['context_family_id'] for w in corrected})
        entry={'site_id':f'L{layer:02d}__{loc}','layer':layer,'location':loc,'corrected_worlds':corrected,'corrected_groups':contexts,'corrected_count':len(corrected),'readout_only':False}
        site_summary.append({**entry,'readout_only':layer==31 and loc==locs[2]})
        if len(corrected)>=2 and len(contexts)>=2 and not (layer==31 and loc==locs[2]):candidates.append(entry)
    independently_selected=[]
    for is_answer in [False,True]:
        eligible=[x for x in candidates if (x['location']==locs[2])==is_answer]
        if eligible:independently_selected.append(min(eligible,key=lambda x:(-x['corrected_count'],-len(x['corrected_groups']),x['layer'],x['location'])))
    sites=read(run/'localization/selected_sites.json')
    assert sites['sites']==independently_selected==complete['selected_sites']
    assert sites['source_raw_sha256']==sha(run/'raw/results.jsonl') and sites['source_discovery_sha256']==sha(run/'discovery/baseline.jsonl')
    result={'status':'PASS_complete_raw_localization','physical_ledger_after':complete['ledger'],'ledger_semantics':'Conservative physical accounting includes18 unrecovered original attempts; not18 additional observations.',
            'unobserved_original_reserved_generations':18,'verified_recovered_generation_rows_through_raw':970,'rows':n,'seed_worlds':seeds,
            'all32x3_grid_complete':True,'independent_whole_answer_grading_PASS':True,'all_before_T_and_after_C_BF16_bits_verified':n,
            'all_semantic_anchor_and_prefix_proofs_verified':n,'oracle_is_privileged':True,'uncapped_ratio_min':min(ratios),'uncapped_ratio_max':max(ratios),
            'source_raw_sha256':sha(run/'raw/results.jsonl'),'selected_sites_sha256':sha(run/'localization/selected_sites.json'),
            'independent_selected_sites':independently_selected,'all_site_behavior':site_summary,'outcomes_by_location':dict(outcomes),
            'L31_prefill_negative_control_native_ID_matches':len(seeds)*2,
            'L31_first_content_is_readout_only_and_excluded_from_primary':True,'recovery_provenance_checkpoint':completed_checkpoint(study,'raw_resume1_provenance',False),**completed_checkpoint(study,'raw')}
    save('raw_localization_evidence_audit.json',result);endpoint_lexical_diagnostic();return result

def endpoint_lexical_diagnostic():
    run=ROOT/'results/ct_or_clear_9b_aligned_sae_20261119/verified_remote/run';prompts=read(run/'discovery/prompts.json')
    records=[]
    for wid in read(run/'discovery/selection.json')['seed_worlds']:
        pair={}
        for role in ['control','trap']:
            cid=wid+'__'+role;p=prompts[cid];proof=p['anchor_proof']['workforce_fact_end'];a,b=proof['token_offset']
            assert p['input_ids'][proof['token_index']]==proof['token_id'] and p['offsets'][proof['token_index']]==[a,b]
            pair[role]={'case_id':cid,'templated_prompt_token_index':proof['token_index'],'token_vocabulary_ID':proof['token_id'],
                        'token_text_from_actual_offset':p['text'][a:b],'question_character_end':proof['question_character_end'],
                        'completed_fact_roles':proof['scope']['completed_fact_roles'],
                        'partially_read_fact_roles':proof['scope']['straddling_or_partially_read_fact_roles']}
        records.append({'world_id':wid,'pair':pair})
    result={'analysis':'semantic_workforce_fact_endpoint_is_not_lexically_identical','model_calls':0,'source_prompt_SHA256':sha(run/'discovery/prompts.json'),
            'examples':records,'position_alignment':'Separate native offsets for matching semantic fact endpoint, never a shared C/T sequence index.',
            'limit':'Endpoint token identity/grammar differs, and T has an extra partial per-worker-rate subject. This is a candidate lexical/prefix confound, not a proven cause of sparse steering failure and not evidence that feature16701 represents N or a trap concept.',
            'source_site_data_or_policy_changed':False}
    save('workforce_endpoint_lexical_diagnostic.json',result);return result

def raw_loss_partial():
    import numpy as np,zipfile
    study=ROOT/'results/ct_or_clear_9b_aligned_sae_20261119';remote=study/'verified_remote';run=remote/'run';loss=OUT/'loss_epoch1';loss.mkdir(exist_ok=True)
    inputs={'runtime_loss_event.json':study/'runtime_loss_event.json','runtime_loss_probe_1.json':study/'runtime_loss_probe_1.json',
            'index_0040.json':study/'transport/stream_index_history/index_0040.json','index_0041.json':study/'transport/stream_index_history/index_0041.json',
            '0039_raw.zip':study/'transport/0039_raw.zip'}
    for name,source in inputs.items():
        target=loss/name
        if not target.exists():
            assert REPLAY_OUTPUT is None,('Missing epoch1 loss evidence dependency',name)
            target.write_bytes(source.read_bytes())
    event=read(loss/'runtime_loss_event.json');snapshot=study/'transport/snapshots/0039_raw'
    assert event['authenticated_active_assignments']==0 and not event['operator_stop_issued'] and event['cause']=='unknown'
    assert event['last_recovered_raw_rows']==750 and event['last_recovered_ledger']=={'generations':950,'TF_forwards':4}
    assert sha(snapshot/'run/raw/results.jsonl')==event['raw_prefix_sha256']=='9a48213c32ef054ad1617f2840ddd1f7c764353fa26df22ca3e0b393bfbdbd60'
    assert event['unrecovered_original_generation_attempt_upper_bound']==18 and event['unrecovered_outputs_are_excluded_from_scientific_observations']
    selected=read(run/'discovery/selection.json');locs=['workforce_fact_end','prompt_end','first_answer_content_prediction']
    ordered=[f'{w}|L{layer}|{loc}' for w in selected['seed_worlds'] for layer in range(32) for loc in locs]
    rows=load_rows(snapshot/'run/raw/results.jsonl');assert len(rows)==750 and [r['probe_id'] for r in rows]==ordered[:750]
    baseline={r['case_id']:r for r in load_rows(run/'discovery/baseline.jsonl')};cases={c['case_id']:c for c in read(BANK/'discovery_dataset.json')['cases']}
    tok=read(run/'tokenizer_receipt.json');cache={}
    for r in rows:
        verify_response(r,cases[r['case_id']],tok['stop_token_ids']);assert len(r['actual_edits'])==1
        e=r['actual_edits'][0];p=remote/e['state_file'];assert sha(p)==e['state_sha256'] and e['uncapped_direct_replacement'] and e['exact_BF16_expected_match']
        with np.load(p) as f:before=f['before_bits'];after=f['after_bits']
        for role,actual in [('trap',before),('control',after)]:
            cid=r['world_id']+'__'+role
            if cid not in cache:
                source=remote/baseline[cid]['state_file'];assert sha(source)==baseline[cid]['state_sha256']
                with np.load(source) as f:cache[cid]=f['states'].copy()
            assert np.array_equal(actual,cache[cid][r['layer'],locs.index(r['location'])])
    batch='0039_raw';manifest=read(snapshot/'checkpoint_manifest.json')
    index=read(loss/'index_0040.json');entry=next(x for x in index['batches'] if x['batch_id']==batch)
    archive=loss/entry['archive'];assert sha(archive)==entry['archive_sha256']
    assert hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()==entry['manifest_sha256']
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for name,proof in manifest.items():
            data=z.read(name);assert len(data)==proof['bytes'] and hashlib.sha256(data).hexdigest()==proof['sha256']
            p=snapshot/name if (snapshot/name).exists() else remote/name
            assert sha(p)==proof['sha256'] and p.stat().st_size==proof['bytes']
    lastACK=study/event['last_local_ACK_file'];assert lastACK.name=='0038_raw.ack.json' and sha(lastACK)==event['last_local_ACK_sha256']
    result={'status':'PASS_recovered_partial_raw_after_runtime_loss','observed_rows':750,'all750_grades_and_direct_C_T_BF16_edits_verified':True,
            'received_prefix_sha256':event['raw_prefix_sha256'],'last_confirmed_local_ACK':lastACK.name,
            'last_complete_received_archive_batch':batch,'last_received_archive_sha256':entry['archive_sha256'],
            'received_last25_archive_CRC_and_all_manifest_SHA_verified':True,'0039_ACK_server_receipt':'unknown; no confirmed local ACK file',
            'received_physical_generation_lower_bound':950,'unrecovered_original_attempt_upper_bound':18,'original_physical_generation_upper_bound':968,
            'unrecovered_outputs_in_scientific_observations':0,'missing_grid_probe_ids':ordered[750:],
            'runtime_loss_cause':'unknown','operator_stop_issued':False,'new_GPU_release':False}
    save('raw_partial_loss_evidence_audit.json',result);return result

def recovery_restore_audit():
    import zipfile
    study=ROOT/'results/ct_or_clear_9b_aligned_sae_20261119';remote=study/'verified_remote';snapshot=study/'transport/snapshots/0039_raw'
    receipt=read(study/'recovery1_restore_receipt.json');manifest=read(study/'recovery1_restore_manifest.json');packet=ROOT/receipt['restore_packet_file']
    assert sha(packet)==receipt['restore_packet_sha256']=='b6368ebbcfbdba35b2012ecf9e1d85cf32cc8c51d4e88a2fd3fe454bf805e07d'
    assert packet.stat().st_size==receipt['restore_packet_bytes']==73394182 and len(manifest)==receipt['payload_files']==879
    assert sha(study/'recovery1_restore_manifest.json')=='0926918d51c67cf6758253a2850f498c81a8e99982463a478f9e87dc7f63038a'
    assert receipt['retained_raw_rows']==750 and receipt['retained_raw_prefix_sha256']==read(OUT/'raw_partial_loss_evidence_audit.json')['received_prefix_sha256']
    assert receipt['observed_ledger']=={'generations':950,'TF_forwards':4} and receipt['conservative_restored_ledger']=={'generations':968,'TF_forwards':4}
    assert receipt['unrecovered_original_generation_ceiling_reserved']==18 and receipt['unrecovered_outputs_used_in_science']==0 and receipt['calibration_and_final_inputs_in_packet']==0
    exceptions={'run/ledger.json','run/committed_npz.json','run/recovery/epoch1_observed_ledger.json','run/recovery/epoch1_observed_committed_npz.json','run/recovery/epoch1_stream_index_provenance_only.json','run/recovery/epoch1_loss_reservation.json'}
    with zipfile.ZipFile(packet) as z:
        assert z.testzip() is None and set(z.namelist())==set(manifest)|{'recovery1_restore_manifest.json'}
        assert z.read('recovery1_restore_manifest.json')==(study/'recovery1_restore_manifest.json').read_bytes()
        for name,proof in manifest.items():
            assert not Path(name).is_absolute() and '..' not in Path(name).parts and name.startswith('run/')
            assert not any(word in name for word in ['calibration','locked_final','/final/'])
            data=z.read(name);assert len(data)==proof['bytes'] and hashlib.sha256(data).hexdigest()==proof['sha256']
            if name not in exceptions:
                p=snapshot/name if (snapshot/name).exists() else remote/name
                assert p.stat().st_size==proof['bytes'] and sha(p)==proof['sha256'],name
        assert json.loads(z.read('run/ledger.json'))==receipt['conservative_restored_ledger']
        assert z.read('run/recovery/epoch1_observed_ledger.json')==(snapshot/'run/ledger.json').read_bytes()
        assert z.read('run/recovery/epoch1_observed_committed_npz.json')==(snapshot/'run/committed_npz.json').read_bytes()
        assert z.read('run/recovery/epoch1_stream_index_provenance_only.json')==(OUT/'loss_epoch1/index_0041.json').read_bytes()
        committed=json.loads(z.read('run/committed_npz.json'))
        assert committed=={name:proof for name,proof in manifest.items() if name.endswith('.npz')}
        details=json.loads(z.read('run/recovery/epoch1_loss_reservation.json'))
        assert all(receipt[key]==value for key,value in details.items())
        assert details['partial_loss_audit_sha256']==sha(OUT/'raw_partial_loss_evidence_audit.json')
        assert details['original_allocation_start_unix']==1795100019.354435 and not details['data_and_source_or_policy_changed']
    result={'status':'PASS_recovery_restore_packet_only','packet_sha256':sha(packet),'packet_bytes':packet.stat().st_size,
            'payload_files':len(manifest),'all_payload_CRC_SHA_and_frozen_epoch1_source_bytes_verified':True,
            'virtual_override_paths':sorted(exceptions),'all_NPZ_committed_only_on_new_backend':len(committed),
            'original_epoch1_ACK_fabricated':False,'calibration_and_final_inputs':0,'original_750_response_prefix_preserved':True,
            'conservative_restored_ledger':receipt['conservative_restored_ledger'],'reservation_is_not_observed_output':18,
            'new_model_forwards_released':False,'adapter_and_exact_QA_job_still_require_separate_launch_approval':True}
    save('recovery1_restore_packet_audit.json',result);return result

def recovery_qa_launch():
    study=ROOT/'results/ct_or_clear_9b_aligned_sae_20261119';work=ROOT/'_workspace/ct_or_clear_9b_aligned_sae_20261119';bundle=work/'bundle'
    packet=read(OUT/'recovery1_restore_packet_audit.json');assert packet['status']=='PASS_recovery_restore_packet_only'
    path=study/'proposed_recovery1_qa_job.json';job=read(path);resume=read(study/'proposed_raw_resume1_job.json');adapter=work/'recovery1_adapter.py'
    assert sha(path)=='8689dd90783b4a05cf8b2200e7cabbe9b0595527040853de4195a4f2402248ad'
    assert sha(adapter)==job['adapter_sha256']==resume['adapter_sha256']=='a9ff84a9603e64f37e3da0eb288343a12799fe8bc185e56d82a2a62c0df02e8b'
    assert job['supervised_launcher_sha256']==sha(work/'launch_supervised_remote.py')=='e098be4305cc5e3aaeea2df9c74a0ea7603f173510d389d511514c460672eb2f'
    assert job['stage']=='recovery1_qa' and job['maximum_new_generations']==2 and job['maximum_new_TF_forwards']==4
    assert job['expected_ledger']=={'generations':968,'TF_forwards':4} and job['expected_ledger_after']=={'generations':970,'TF_forwards':8}
    assert job['original_allocation_start_unix']==1795100019.354435 and not job['original_clock_reset']
    assert job['raw_prefix_sha256']==read(OUT/'raw_partial_loss_evidence_audit.json')['received_prefix_sha256']
    assert job['raw_prefix_bytes']==(study/'transport/snapshots/0039_raw/run/raw/results.jsonl').stat().st_size
    assert job['restore_manifest_sha256']==sha(study/'recovery1_restore_manifest.json')
    assert job['preallocation_GO_sha256']==sha(study/'root_recovery1_preallocation_GO.json')=='a9837bd727394910c67c22e37905a67e8bf3e47048dc2f420096d1c284d6a36c'
    for key,file in [('plan_sha256','baseline_plan.json'),('source_manifest_sha256','source_manifest.json'),('root_protocol_sha256','root_protocol_v2.json')]:assert job[key]==sha(bundle/file)
    assert job['dataset_sha256']==sha(BANK/'discovery_dataset.json') and job['unrecovered_original_generation_reservation']==18
    for name,proof in read(bundle/'source_manifest.json').items():assert sha(bundle/name)==proof['sha256'] and (bundle/name).stat().st_size==proof['bytes']
    text=adapter.read_text(encoding='utf8')
    assert "stage_one.raw(n,data,resume)" in text and "ctx.finish(new_generations=2,new_TF_forwards=4" in text
    assert "resume.checkpoint('raw_resume1_provenance')" in text
    result={'status':'PASS_recovery1_QA_launch','audit_release':True,'stage':'recovery1_qa','job_sha256':sha(path),'adapter_sha256':sha(adapter),
            'supervised_launcher_sha256':job['supervised_launcher_sha256'],'plan_sha256':job['plan_sha256'],'source_manifest_sha256':job['source_manifest_sha256'],
            'root_protocol_sha256':job['root_protocol_sha256'],'source_restore_packet_audit_sha256':sha(OUT/'recovery1_restore_packet_audit.json'),
            'source_raw_loss_audit_sha256':sha(OUT/'raw_partial_loss_evidence_audit.json'),'preallocation_GO_sha256':job['preallocation_GO_sha256'],
            'expected_start_ledger':job['expected_ledger'],'expected_end_ledger':job['expected_ledger_after'],'unobserved_original_reserved_generations':18,
            'new_generations':2,'new_TF_forwards':4,'original_allocation_start_unix':1795100019.354435,
            'scientific_source_grid_and_weights_unchanged':True,'calibration_inputs':0,'final_inputs':0,
            'preconditions':['Same owned replacement L4, frozen software/model shards and zero other model memory verified by supervised launcher/Native before forward.','Hold recovery1 QA ACK until independent C/T32x3 state, logits, ID, full-answer identity and accounting review.','Original raw config and observed750 prefix remain byte exact.'],
            'raw_resume_release':False,'scope':'Replacement runtime equivalence QA only; separate exact raw-resume GO remains required after actual-QA PASS.'}
    save('recovery1_QA_launch_approval.json',result);return result

def recovery_actual_qa():
    import numpy as np
    study=ROOT/'results/ct_or_clear_9b_aligned_sae_20261119';remote=study/'verified_remote';run=remote/'run';folder=run/'recovery1_qa'
    snapshots=list((study/'transport/epoch2/snapshots').glob('*_recovery1_qa_complete'));assert len(snapshots)==1;snapshot=snapshots[0]
    manifest=read(snapshot/'checkpoint_manifest.json')
    for name,proof in manifest.items():
        p=snapshot/name if (snapshot/name).exists() else remote/name
        assert p.stat().st_size==proof['bytes'] and sha(p)==proof['sha256'],name
    complete=read(folder/'complete.json');assert complete['ledger']=={'generations':970,'TF_forwards':8} and complete['new_generations']==2 and complete['new_TF_forwards']==4
    assert complete['conservative_counter_includes_unrecovered_original_reservation']==18
    jobpath=run/'configs/recovery1_qa/job.json';job=read(jobpath);go=read(run/'configs/recovery1_qa/GO.json')
    assert sha(jobpath)==go['job_sha256']=='8689dd90783b4a05cf8b2200e7cabbe9b0595527040853de4195a4f2402248ad'
    assert go['adapter_sha256']==job['adapter_sha256']=='a9ff84a9603e64f37e3da0eb288343a12799fe8bc185e56d82a2a62c0df02e8b'
    assert go['audit_release_sha256']==sha(OUT/'recovery1_QA_launch_approval.json') and go['root_release'] and go['audit_release']
    old={r['qa_label']:r for r in load_rows(run/'qa/results.jsonl')};actual=load_rows(folder/'results.jsonl');assert len(actual)==2
    cases={c['case_id']:c for c in read(BANK/'discovery_dataset.json')['cases']};tok=read(run/'tokenizer_receipt.json')
    prompts=read(folder/'prompts.json');oldprompts=read(run/'qa/prompts.json');labels=set()
    for r in actual:
        role=r['role'];labels.add(role);previous=old['native_'+role];assert r['qa_label']=='recovery1_native_'+role
        verify_response(r,cases[r['case_id']],tok['stop_token_ids']);assert r['generated_ids']==previous['generated_ids'] and not r['actual_edits']
        assert r['case_id']==previous['case_id'] and prompts[r['case_id']]==oldprompts[r['case_id']]
        assert sha(remote/r['state_file'])==r['state_sha256'] and sha(remote/r['first_content_logits_file'])==r['first_content_logits_sha256']
        with np.load(remote/r['state_file']) as current,np.load(remote/previous['state_file']) as prior:
            assert set(current.files)==set(prior.files)=={'states','available'}
            assert all(np.array_equal(current[key],prior[key]) for key in current.files)
        with np.load(remote/r['first_content_logits_file']) as current,np.load(remote/previous['first_content_logits_file']) as prior:
            assert np.array_equal(current['logits'],prior['logits'])
    assert labels=={'control','trap'}
    tf=read(folder/'secondary_score_identity.json');oldtf=read(run/'qa/secondary_score_identity.json');assert tf['absolute_tolerance']==1e-5
    assert tf['unmodified']['scores']==tf['zero']['scores'];differences={}
    for label in ['unmodified','zero']:
        differences[label]={key:tf[label]['scores'][key]-oldtf[label]['scores'][key] for key in ['gold','lure']}
        assert all(abs(x)<1e-5 for x in differences[label].values()) and differences[label]==tf['difference_from_original'][label]
        assert tf[label]['answer_lengths']==oldtf[label]['answer_lengths'] and tf[label]['accepted_stop_token_ids']==tok['stop_token_ids']
    assert sha(snapshot/'run/raw/results.jsonl')==job['raw_prefix_sha256'] and len(load_rows(snapshot/'run/raw/results.jsonl'))==750
    original=study/'transport/snapshots/0039_raw/run/configs/raw'
    assert all(sha(run/'configs/raw'/name)==sha(original/name) for name in ['job.json','GO.json'])
    model=read(remote/'model_receipt_9b.json');plan=read(ROOT/'_workspace/ct_or_clear_9b_aligned_sae_20261119/bundle/baseline_plan.json')
    assert model['model']==plan['models']['9b'] and model['baseline_plan_sha256']==job['plan_sha256'] and model['GPU']=='NVIDIA L4'
    assert model['unquantized_BF16'] and not any(model[key] for key in ['CPU_offload','thinking','sampling','TF32'])
    assert model['torch']=='2.14.1+cu130' and model['transformers']=='5.21.0' and read(remote/'runtime_start.json')['unix']==1795100019.354435
    result={'status':'PASS_actual_recovery1_QA2_4','audit_release':True,'conservative_ledger_after':complete['ledger'],'reserved_unobserved_original_generations':18,
            'verified_recovered_generation_rows_through_QA':952,'new_QA_rows':2,'both_C_T_native_IDs_and_all32x3_BF16_states_exact':True,
            'both_C_T_first_content_logits_exact':True,'all_prompt_text_tokenIDs_and_scopes_exact':True,'full_answer_unmodified_zero_exact':True,
            'full_answer_score_difference_from_original':differences,'comparison_absolute_tolerance':1e-5,'original_raw750_and_config_bytes_unchanged':True,
            'job_sha256':sha(jobpath),'GO_sha256':sha(run/'configs/recovery1_qa/GO.json'),'source_launch_audit_sha256':sha(OUT/'recovery1_QA_launch_approval.json'),
            'original_allocation_start_unix':1795100019.354435,'raw_resume_release':False}
    save('recovery1_runtime_QA_audit.json',result)
    local={'audit_release':True,'issuer':'combined_research_audit_1115','stage':'recovery1_qa_local_ACK_only',
           'actual_QA_audit_sha256':sha(OUT/'recovery1_runtime_QA_audit.json'),'job_sha256':sha(jobpath),
           'original_allocation_start_unix':1795100019.354435,'scope':'Release recovered recoveryQA checkpoint ACK only; exact raw-resume launch still requires separate audit/GO.'}
    target=study/'recovery1_qa_local_GO.json'
    if target.exists():assert read(target)==local
    else:
        assert REPLAY_OUTPUT is None;target.write_text(json.dumps(local,indent=2)+'\n',encoding='utf8')
    return result

def raw_resume_launch():
    study=ROOT/'results/ct_or_clear_9b_aligned_sae_20261119';run=study/'verified_remote/run';qa=read(OUT/'recovery1_runtime_QA_audit.json')
    assert qa['status']=='PASS_actual_recovery1_QA2_4' and qa['audit_release']
    path=study/'proposed_raw_resume1_job.json';job=read(path)
    assert sha(path)=='dc5abc76cc09fa06722999cf48589c038c436df27792b12e2f7c9ca8ac50766c'
    assert job['stage']=='raw' and job['maximum_new_generations']==18 and job['maximum_new_TF_forwards']==0
    assert job['expected_ledger']==read(run/'ledger.json')==qa['conservative_ledger_after']=={'generations':970,'TF_forwards':8}
    assert job['expected_ledger_after']=={'generations':988,'TF_forwards':8} and job['missing_probe_ids']==read(OUT/'raw_partial_loss_evidence_audit.json')['missing_grid_probe_ids']
    assert job['raw_prefix_sha256']==sha(run/'raw/results.jsonl') and job['discovery_baseline_sha256']==sha(run/'discovery/baseline.jsonl')
    result={'status':'PASS_raw_resume1_launch','audit_release':True,'stage':'raw','job_sha256':sha(path),'adapter_sha256':job['adapter_sha256'],
            'plan_sha256':job['plan_sha256'],'source_manifest_sha256':job['source_manifest_sha256'],'root_protocol_sha256':job['root_protocol_sha256'],
            'source_actual_recovery_QA_audit_sha256':sha(OUT/'recovery1_runtime_QA_audit.json'),'new_generations':18,'new_TF_forwards':0,
            'preserved_raw_prefix_sha256':job['raw_prefix_sha256'],'missing_probe_ids':job['missing_probe_ids'],'original_config_is_not_overwritten':True,
            'expected_start_ledger':job['expected_ledger'],'expected_end_ledger':job['expected_ledger_after'],'reserved_unobserved_original_generations':18,
            'original_allocation_start_unix':1795100019.354435,'scope':'Original raw function fills exact18 unobserved keys; no original750 repetition, new selection rule or heldout inputs.',
            **completed_checkpoint(study,'recovery1_qa')}
    save('raw_resume1_launch_approval.json',result);return result

def fit_launch():
    study=ROOT/'results/ct_or_clear_9b_aligned_sae_20261119';run=study/'verified_remote/run';bundle=ROOT/'_workspace/ct_or_clear_9b_aligned_sae_20261119/bundle'
    evidence=read(OUT/'raw_localization_evidence_audit.json');assert evidence['status']=='PASS_complete_raw_localization'
    path=study/'proposed_fit_train_job.json';job=read(path);chosen=read(run/'discovery/selection.json')
    sites=read(run/'localization/selected_sites.json')['sites'];nseeds=len(chosen['seed_worlds']);ncp=len(sites)*2;nroles=len(chosen['train_worlds'])*4
    maxgen=ncp*(nseeds*7+nroles*2);maxtf=2*nseeds*len(sites)+2*nseeds*ncp*16
    assert job['stage']=='fit_train' and job['maximum_new_generations']==maxgen and job['maximum_new_TF_forwards']==maxtf
    assert job['expected_ledger']==read(run/'ledger.json')==evidence['physical_ledger_after']
    assert job['original_allocation_start_unix']==1795100019.354435
    for key,file in [('plan_sha256','baseline_plan.json'),('source_manifest_sha256','source_manifest.json'),('root_protocol_sha256','root_protocol_v2.json'),('code_sha256','worker.py')]:assert job[key]==sha(bundle/file)
    assert job['dataset_sha256']==sha(bundle/job['dataset_file'])==sha(BANK/'discovery_dataset.json')
    assert job['discovery_baseline_sha256']==sha(run/'discovery/baseline.jsonl') and job['selected_sites_sha256']==sha(run/'localization/selected_sites.json')
    checkpoint=completed_checkpoint(study,'raw')
    result={'status':'PASS_fit_train_launch','audit_release':True,'stage':'fit_train','job_sha256':sha(path),
            'plan_sha256':job['plan_sha256'],'source_manifest_sha256':job['source_manifest_sha256'],'root_protocol_sha256':job['root_protocol_sha256'],
            'worker_sha256':job['code_sha256'],'source_actual_raw_audit_sha256':sha(OUT/'raw_localization_evidence_audit.json'),
            'source_discovery_baseline_sha256':job['discovery_baseline_sha256'],'selected_sites_sha256':job['selected_sites_sha256'],
            'sites':sites,'seed_worlds':chosen['seed_worlds'],'actual_train_panel_worlds':chosen['train_worlds'],
            'checkpoint_analyses':ncp,'maximum_new_generations':maxgen,'maximum_new_TF_forwards':job['maximum_new_TF_forwards'],
            'expected_start_ledger':job['expected_ledger'],'original_allocation_start_unix':1795100019.354435,
            'calibration_inputs':0,'final_inputs':0,'preconditions':['All actual policy results and 7 decomposition diagnostics remain in their intended denominators.','Freeze all training policy bytes and predeclared diagnostic before any calibration input release.'],
            'scope':'Discovery-only aligned SAE diagnostics, proposals and actual bounded fixed-vector training policies under frozen sources.',**checkpoint}
    save('fit_train_launch_approval.json',result);return result

def fit_actual():
    import numpy as np
    study=ROOT/'results/ct_or_clear_9b_aligned_sae_20261119';remote=study/'verified_remote';run=remote/'run';folder=run/'fit_train'
    data=read(BANK/'discovery_dataset.json');worlds={w['world_id']:w for w in data['worlds']};cases={c['case_id']:c for c in data['cases']}
    baseline=load_rows(run/'discovery/baseline.jsonl');native={r['case_id']:r for r in baseline};chosen=read(run/'discovery/selection.json')
    discovery_prompts=read(run/'discovery/prompts.json')
    jobpath=run/'configs/fit_train/job.json';job=read(jobpath);go=read(run/'configs/fit_train/GO.json')
    assert sha(jobpath)==go['job_sha256']=='77ee4787927189dd8944fda6a26bada512a388b6b62c536f93d7b8dace7c3d16'
    assert go['audit_release_sha256']==sha(OUT/'fit_train_launch_approval.json') and go['root_release'] and go['audit_release']
    assert job['expected_ledger']==read(run/'raw/complete.json')['ledger'] and job['maximum_new_generations']==608 and job['maximum_new_TF_forwards']==1056
    seeds=chosen['seed_worlds'];sites=read(run/'localization/selected_sites.json')['sites'];freeze=read(folder/'train_freeze.json');complete=read(folder/'complete.json')
    tok=read(run/'tokenizer_receipt.json');catalog=read(ROOT/'_workspace/ct_or_clear_9b_aligned_sae_20261119/bundle/SAE_catalog.json')['checkpoints']
    assert freeze['source_discovery_sha256']==sha(run/'discovery/baseline.jsonl') and freeze['source_sites_sha256']==sha(run/'localization/selected_sites.json')
    assert freeze['frozen_before_calibration_input_release'] and freeze['root_protocol_sha256']==sha(ROOT/'_workspace/ct_or_clear_9b_aligned_sae_20261119/bundle/root_protocol_v2.json')
    panel_base=[r for r in baseline if r['world_id'] in chosen['train_worlds']];panel_ids={r['case_id'] for r in panel_base}
    assert freeze['train_panel_case_ids']==sorted(panel_ids) and len(panel_ids)==len(chosen['train_worlds'])*4
    locs=['workforce_fact_end','prompt_end','first_answer_content_prediction'];state_cache={}
    def state(cid,site):
        if cid not in state_cache:
            r=native[cid];p=remote/r['state_file'];assert sha(p)==r['state_sha256']
            with np.load(p) as f:state_cache[cid]=(f['states'].copy(),f['available'].copy())
        bits,mask=state_cache[cid];li=locs.index(site['location'])
        return bits[site['layer'],li] if mask[li] else None
    def floats(bits):return (bits.astype(np.uint32)<<16).view(np.float32)
    def good(r):return r['valid'] and r['grade']['outcome']=='correct'
    raw={(r['world_id'],r['layer'],r['location']):r for r in load_rows(run/'raw/results.jsonl')}
    native_scores=load_rows(folder/'native_secondary_scores.jsonl') if (folder/'native_secondary_scores.jsonl').exists() else []
    score_by={(r['world_id'],r['layer'],r['location']):r for r in native_scores};assert len(score_by)==len(native_scores)
    policies=[];metrics=[];summary=[];decompositions=0;train_rows=0;TF_rows=0
    for site in sites:
        for k in [50,100]:
            letter={'workforce_fact_end':'W','prompt_end':'P','first_answer_content_prediction':'A'}[site['location']]
            sub=folder/f"L{site['layer']:02d}{letter}_K{k}";cp=read(sub/'checkpoint.json')
            assert cp==catalog[f"9b_k{k}_L{site['layer']:02d}"] and cp['top_k']==k
            quality=read(sub/'quality.json');qr={r['case_id']:r for r in quality['per_state']};assert len(qr)==96
            hs=[];errors=[]
            for cid,r in qr.items():
                bits=state(cid,site);assert r['available']==(bits is not None)
                if bits is None:continue
                h=floats(bits);assert np.isclose(float(h@h),r['state_energy'],rtol=2e-6)
                assert 0<=r['L0']<=k and r['error_energy']>=0
                assert np.isclose(r['relative_squared_error'],r['error_energy']/r['state_energy'],rtol=1e-12)
                hs.append(h);errors.append(r['error_energy'])
            matrix=np.asarray(hs,dtype=np.float64);den=float(((matrix-matrix.mean(0))**2).sum())
            assert quality['sample_count']==len(hs) and np.isclose(quality['cohort_centered_denominator'],den,rtol=1e-12)
            assert np.isclose(quality['sum_squared_reconstruction_error'],sum(errors),rtol=1e-12)
            assert np.isclose(quality['centered_FVU'],sum(errors)/den,rtol=1e-12) and quality['quality_is_not_a_behavioral_gate']
            dr=load_rows(sub/'decomposition.jsonl');labels=['self_T_identity','raw_C_oracle','full_SAE_C_minus_T_oracle','reconstruction_error_difference_only','T_reconstruction_only','wrong_world_C_same_gold_different_N','wrong_world_C_different_gold_same_N']
            algebra=read(sub/'decomposition_algebra.json');assert len(algebra)==len(seeds) and [p['world_id'] for p in algebra]==seeds
            for proof in algebra:
                w=proof['world_id'];cb=state(w+'__control',site);tb=state(w+'__trap',site)
                assert proof['available']==(cb is not None and tb is not None)
                if not proof['available']:continue
                rn=float(np.linalg.norm(floats(cb)-floats(tb)))
                assert np.isclose(proof['raw_norm'],rn,rtol=2e-6)
                assert 0<=proof['algebra_float64_reference_max_absolute_error']<1e-9
                assert 0<=proof['algebra_max_absolute_error']<=proof['algebra_FP32_round_bound_max']
                assert proof['full_SAE_norm']>=0 and proof['error_difference_norm']>=0
                assert np.isclose(proof['decoded_raw_norm_ratio'],proof['full_SAE_norm']/rn,rtol=2e-6)
            by={(r['world_id'],r['decomposition_label']):r for r in dr};assert len(by)==len(dr)==len(seeds)*7
            assert set(by)=={(w,label) for w in seeds for label in labels}
            for r in dr:
                verify_response(r,cases[r['case_id']],tok['stop_token_ids']);wid=r['world_id'];label=r['decomposition_label'];target=state(r['case_id'],site)
                assert r['checkpoint_id']==cp['checkpoint_id'] and r['layer']==site['layer'] and r['location']==site['location']
                privileged=label not in ['self_T_identity','T_reconstruction_only']
                assert r['privileged_C_donor']==r['privileged_oracle']==privileged and len(r['actual_edits'])<=1
                if label=='self_T_identity':assert r['generated_ids']==native[wid+'__trap']['generated_ids']
                if label=='raw_C_oracle':assert r['generated_ids']==raw[(wid,site['layer'],site['location'])]['generated_ids']
                if label.startswith('wrong_world_C_'):
                    samegold=label.endswith('same_gold_different_N');targetw=worlds[wid];tg=Fraction(targetw['answer_spec']['gold']);tn=targetw['oracle']['workers']
                    candidates=[w for w in worlds if w!=wid and good(native[w+'__control']) and ((Fraction(worlds[w]['answer_spec']['gold'])==tg and worlds[w]['oracle']['workers']!=tn) if samegold else (Fraction(worlds[w]['answer_spec']['gold'])!=tg and worlds[w]['oracle']['workers']==tn))]
                    kind='same_gold_different_N' if samegold else 'different_gold_same_N'
                    candidates.sort(key=lambda w:(worlds[w]['context_family_id']==targetw['context_family_id'],hashlib.sha256(('aligned1119_wrongdonor|'+wid+'|'+kind+'|'+w).encode()).hexdigest()))
                    expected_donor=candidates[0] if candidates else None
                    assert r['donor_world_id']==expected_donor
                else:assert r['donor_world_id']==wid
                if r['donor_world_id'] is not None:
                    donor=worlds[r['donor_world_id']];assert r['donor_N']==donor['oracle']['workers'] and r['donor_gold']==donor['answer_spec']['gold']
                    role='control' if privileged else 'trap';donor_id=r['donor_world_id']+'__'+role
                    assert r['donor_native_valid_correct']==good(native[donor_id]) and r['donor_native_prefix']==native[donor_id]['native_boundary']
                    assert r['oracle_donor_case_id']==donor_id
                if not r['actual_edits']:
                    assert r['missing_edit_boundary'];continue
                e=r['actual_edits'][0];p=remote/e['state_file'];assert sha(p)==e['state_sha256']
                with np.load(p) as z:b=z['before_bits'];a=z['after_bits']
                assert np.array_equal(b,target) and e['exact_BF16_expected_match'] and e['latent_reencoded']
                assert e['layer']==site['layer'] and e['location']==site['location']
                bn=float(np.linalg.norm(floats(b)));dn=float(np.linalg.norm(floats(a)-floats(b)))
                assert np.isclose(bn,e['before_norm'],rtol=2e-6) and np.isclose(dn,e['actual_delta_norm'],rtol=2e-6,atol=1e-7)
                if e.get('uncapped_direct_replacement'):
                    role='control' if privileged else 'trap';donor=state(r['donor_world_id']+'__'+role,site)
                    assert np.array_equal(a,donor) and e['donor_bits_sha256']==r['donor_state_bits_sha256']==hashlib.sha256(donor.tobytes()).hexdigest()
                else:assert e['dose']==e['scale_after_cap_rounding']==1 and not e['fallback_zero']
            full=[r for r in dr if r['decomposition_label']=='full_SAE_C_minus_T_oracle' and good(r)]
            mechanism=site['corrected_count']>=2 and len(site['corrected_groups'])>=2 and len(full)>=2 and len({worlds[r['world_id']]['context_family_id'] for r in full})>=2
            meta=read(sub/'contrast_metadata.json');pool=read(sub/'pool.json');proposals=read(sub/'feature_proposals.json')
            assert meta['all_fit_ids']==chosen['native_TSP_worlds'] and len(set(meta['all_fit_ids']))==len(meta['all_fit_ids'])
            with np.load(sub/'contrasts.npz') as z:contrast={key:z[key].copy() for key in z.files}
            coefficients=contrast['coefficients'];adjusted=contrast['adjusted'];mask=contrast['available_mask'];craw=contrast['raw_C'];traw=contrast['raw_T'];allfit=meta['all_fit_ids']
            assert coefficients.shape==(65536,) and craw.shape==traw.shape==(len(allfit),65536) and mask.shape==(len(allfit),)
            assert all(np.isfinite(x).all() for x in contrast.values())
            expected_mask=[state(w+'__control',site) is not None and state(w+'__trap',site) is not None for w in allfit]
            assert mask.tolist()==expected_mask and meta['available_fit_ids']==[w for w,m in zip(allfit,expected_mask) if m]
            assert adjusted.shape==(int(mask.sum()),65536) and not np.count_nonzero(craw[~mask]) and not np.count_nonzero(traw[~mask])
            means=adjusted.mean(axis=0,dtype=np.float64).astype(np.float32) if len(adjusted) else np.zeros(65536,dtype=np.float32)
            assert np.array_equal(coefficients,means)
            nuisance=[w for w in chosen['both_correct_worlds'] if state(w+'__control',site) is not None and state(w+'__trap',site) is not None]
            nuisance_gate=len(nuisance)>=4 and len({worlds[w]['context_family_id'] for w in nuisance})>=2
            assert meta['available_nuisance_ids']==nuisance and meta['nuisance_gate_pass']==nuisance_gate
            rawcells=defaultdict(list)
            if nuisance_gate:
                for w in nuisance:
                    cell=(worlds[w]['oracle']['workers'],str(Fraction(worlds[w]['answer_spec']['gold'])))
                    rawcells[cell].append(floats(state(w+'__control',site))-floats(state(w+'__trap',site)))
            rawmeans={key:np.mean(values,axis=0,dtype=np.float64).astype(np.float32) for key,values in rawcells.items()}
            global_raw=np.mean(list(rawmeans.values()),axis=0,dtype=np.float64).astype(np.float32) if rawmeans else np.zeros(4096,dtype=np.float32)
            residualized_raw=[];unadjusted_raw=[]
            for w in meta['available_fit_ids']:
                cell=(worlds[w]['oracle']['workers'],str(Fraction(worlds[w]['answer_spec']['gold'])))
                nuisance_raw=rawmeans.get(cell,global_raw) if nuisance_gate else np.zeros(4096,dtype=np.float32)
                raw_difference=floats(state(w+'__control',site))-floats(state(w+'__trap',site))
                unadjusted_raw.append(raw_difference);residualized_raw.append(raw_difference-nuisance_raw)
            expected_raw=np.mean(residualized_raw,axis=0,dtype=np.float64).astype(np.float32) if residualized_raw else np.zeros(4096,dtype=np.float32)
            assert np.array_equal(contrast['raw_vector'],expected_raw),'Residual raw nuisance control differs from frozen matching rule'
            estimators={r['world_id']:r for r in meta['estimators']};assert set(estimators)==set(allfit)
            cells=Counter((worlds[w]['oracle']['workers'],str(Fraction(worlds[w]['answer_spec']['gold']))) for w in nuisance)
            for w in meta['available_fit_ids']:
                cell=(worlds[w]['oracle']['workers'],str(Fraction(worlds[w]['answer_spec']['gold'])))
                est='same_N_gold_cell_mean' if nuisance_gate and cell in cells else 'equal_weight_available_N_gold_cell_means' if nuisance_gate else 'none_syntax_confounded'
                assert estimators[w]['estimator']==est and estimators[w]['matching_world_count']==(cells[cell] if est=='same_N_gold_cell_mean' else len(nuisance) if nuisance_gate else 0)
            qualified={}
            for fid in np.flatnonzero(coefficients!=0):
                sign=1 if coefficients[fid]>0 else -1;nonzero=adjusted[:,fid]!=0
                stability=float((np.sign(adjusted[nonzero,fid])==sign).mean()) if nonzero.any() else 0
                support=mask&((craw[:,fid]>0)|(traw[:,fid]>0));tsupport=mask&(traw[:,fid]>0)
                groups=sorted({worlds[w]['context_family_id'] for w,m in zip(allfit,support) if m});tgroups=sorted({worlds[w]['context_family_id'] for w,m in zip(allfit,tsupport) if m})
                if stability>=.75 and support.sum()*2>=len(allfit) and len(groups)>=2 and (sign>0 or (tsupport.sum()*2>=len(allfit) and len(tgroups)>=2)):
                    qualified[int(fid)]={'coefficient':float(coefficients[fid]),'sign_stability':stability,'raw_C_or_T_support_count':int(support.sum()),'raw_C_or_T_support_groups':groups,'raw_T_support_count':int(tsupport.sum()),'raw_T_support_groups':tgroups}
            assert pool.get('qualified_before_cap',len(qualified))==len(qualified) and len(pool['features'])<=16
            for f in pool['features']:
                for key,value in qualified[f['feature_id']].items():assert f[key]==value
                assert np.isfinite(f['decoder_column_norm']) and f['decoder_column_norm']>=0 and np.isclose(f['proposal_magnitude'],abs(f['coefficient'])*f['decoder_column_norm'],rtol=1e-12)
            assert pool['features']==sorted(pool['features'],key=lambda q:(-q['proposal_magnitude'],-q['sign_stability'],q['feature_id']))
            tf=load_rows(sub/'individual_TF.jsonl') if (sub/'individual_TF.jsonl').exists() else [];TF_rows+=len(tf)
            tf_by={(r['feature_id'],r['world_id']):r for r in tf};assert len(tf_by)==len(tf)
            poolby={f['feature_id']:f for f in pool['features']};expected_tf={(fid,w) for fid in poolby for w in seeds if state(w+'__trap',site) is not None and native[w+'__trap']['native_boundary'].get('boundary_prefix_ids')==tok['canonical_prefix_token_ids']}
            assert set(tf_by)==expected_tf
            for r in tf:
                base=score_by[(r['world_id'],site['layer'],site['location'])]
                assert r['coefficient']==poolby[r['feature_id']]['coefficient'] and r['baseline_margin']==base['margin']
                assert np.isclose(r['margin'],r['scores']['gold']-r['scores']['lure'],rtol=1e-12,atol=1e-12)
                assert np.isclose(r['margin_gain'],r['margin']-base['margin'],rtol=1e-12,atol=1e-12)
                assert r['secondary_only'] and r['accepted_stop_token_ids']==tok['stop_token_ids']
                for label in ['gold','lure']:assert r['edit'][label]['dose']==.5 and r['edit'][label]['actual_ratio']<=.1000001 and r['terminal_logprob'][label]<=0
            assert len(proposals['all'])==len(poolby) and {p['feature_id'] for p in proposals['all']}==set(poolby)
            for p in proposals['all']:
                assert all(p[key]==value for key,value in poolby[p['feature_id']].items())
                vals=[r['margin_gain'] for r in tf if r['feature_id']==p['feature_id']]
                assert p['scored_world_count']==len(vals) and (p['mean_margin_gain']==float(np.mean(vals)) if vals else p['mean_margin_gain'] is None)
                assert p['omitted_world_ids']==[w for w in seeds if (p['feature_id'],w) not in tf_by]
            improving=sorted([p for p in proposals['all'] if p['mean_margin_gain'] is not None and p['mean_margin_gain']>0],key=lambda p:(-p['mean_margin_gain'],-p['sign_stability'],p['feature_id']))[:4]
            assert proposals['selected']==improving and proposals['secondary_only']
            if improving:
                vp=sub/'fixed_vectors.npz'
                with np.load(vp) as z:v=z['SAE_vector'].copy();rv=z['raw_vector'];ids=z['feature_ids'].tolist();coef=z['coefficients'].copy()
                assert ids==[p['feature_id'] for p in improving] and np.array_equal(coef,np.asarray([p['coefficient'] for p in improving],dtype=np.float32))
                assert np.array_equal(rv,contrast['raw_vector']) and v.shape==(4096,) and np.isfinite(v).all()
                for dose in [.5,1.]:
                    rr=load_rows(sub/f'train_dose{dose:g}.jsonl');assert len(rr)==len(panel_ids) and {r['case_id'] for r in rr}==panel_ids
                    p=rr[0]['policy'];assert all(r['policy']==p for r in rr) and p['dose']==dose and p['norm_cap_ratio']==.1
                    assert p['feature_ids']==ids and np.array_equal(np.asarray(p['coefficients'],dtype=np.float32),coef) and p['vector_sha256']==sha(vp)
                    assert p['contrasts_sha256']==sha(sub/'contrasts.npz') and p['fit_worlds']==allfit and p['actual_panel_worlds']==chosen['train_worlds'] and p['mechanism_gate']==mechanism
                    for r in rr:
                        verify_response(r,cases[r['case_id']],tok['stop_token_ids']);assert r['policy_id']==p['policy_id'] and r['control']=='SAE_fixed'
                        expected=state(r['case_id'],site) if r['role'] in ['control','trap'] else None
                        proof=actual_add_event(remote,r,v,dose,ids,expected_bits=expected,top_k=k)
                        if proof:event_position_check(proof['event'],r,p,discovery_prompts[r['case_id']],tok['canonical_prefix_token_ids'])
                    metric=independent_policy_metrics(rr,panel_base,p,worlds);compare_metric(metric,read(sub/f'metrics_dose{dose:g}.json'))
                    policies.append(p);metrics.append(metric);train_rows+=len(rr)
            else:assert read(sub/'no_feature_policy.json')['mechanism_gate']==mechanism
            def adjustment_description(before,after):
                un=float(np.linalg.norm(before));an=float(np.linalg.norm(after))
                return {'unadjusted_mean_norm':un,'adjusted_mean_norm':an,'adjusted_over_unadjusted_norm':an/un if un else None,
                        'unadjusted_adjusted_cosine':float(np.dot(before,after)/(un*an)) if un and an else None}
            unadjusted_z=np.mean(craw[mask]-traw[mask],axis=0,dtype=np.float64).astype(np.float32) if mask.any() else np.zeros(65536,dtype=np.float32)
            unadjusted_h=np.mean(unadjusted_raw,axis=0,dtype=np.float64).astype(np.float32) if unadjusted_raw else np.zeros(4096,dtype=np.float32)
            estimator_diagnostic={'latent':adjustment_description(unadjusted_z,coefficients),'raw':adjustment_description(unadjusted_h,expected_raw),
                'nuisance_worlds':len(nuisance),'nuisance_N_gold_cells':len(cells),'nuisance_gate_pass':nuisance_gate,
                'selection_changed':False,'interpretation':'Descriptive subtraction size/direction only; norm shrinkage is not proof of a causal nuisance or a reason to retune the frozen estimator.'}
            decompositions+=len(dr);summary.append({'checkpoint_id':cp['checkpoint_id'],'layer':site['layer'],'location':site['location'],'centered_FVU':quality['centered_FVU'],
                'raw_correct':sum(good(r) for r in dr if r['decomposition_label']=='raw_C_oracle'),'full_SAE_correct':len(full),'mechanism_gate':mechanism,
                'decomposition_outcomes':{label:dict(Counter(r['grade']['outcome'] for r in dr if r['decomposition_label']==label)) for label in labels},
                'qualified_features':len(qualified),'proposal_pool':len(pool['features']),'selected_feature_ids':[p['feature_id'] for p in improving],
                'contrast_adjustment_diagnostics':estimator_diagnostic})
    pm={p['policy_id']:p for p in policies};mm={m['policy_id']:m for m in metrics};assert len(pm)==len(policies)<=8
    rank=lambda pid:(-mm[pid]['corrected_TSP_count'],-mm[pid]['corrected_group_count'],pm[pid]['dose'],pm[pid]['layer'],pid)
    shortlist=sorted([pid for pid in pm if mm[pid]['primary_eligible']],key=rank)[:2]
    diagnostic=min(pm,key=lambda pid:(-mm[pid]['corrected_TSP_count'],mm[pid]['loss_count'],pm[pid]['dose'],pm[pid]['layer'],pid)) if pm else None
    assert freeze['shortlist']==[pm[pid] for pid in shortlist] and freeze['diagnostic']==(pm[diagnostic] if diagnostic else None)
    assert freeze['all_policies']==policies and len(freeze['all_training_policy_metrics'])==len(metrics)
    for saved,metric in zip(freeze['all_training_policy_metrics'],metrics):compare_metric(metric,saved)
    raw_end=read(run/'raw/complete.json')['ledger']
    expected_ledger={'generations':raw_end['generations']+decompositions+train_rows,'TF_forwards':raw_end['TF_forwards']+2*len(native_scores)+2*TF_rows}
    assert complete['ledger']==expected_ledger and complete['train_freeze_sha256']==sha(folder/'train_freeze.json')
    result={'status':'PASS_complete_fit_train','physical_ledger_after':complete['ledger'],'source_train_freeze_sha256':sha(folder/'train_freeze.json'),
            'unobserved_original_reserved_generations':18,'verified_recovered_generation_rows_through_stage':complete['ledger']['generations']-18,
            'checkpoint_analysis_count':len(summary),'unique_checkpoint_count':len({x['checkpoint_id'] for x in summary}),'checkpoint_summary':summary,'decomposition_rows':decompositions,'actual_training_rows':train_rows,
            'individual_TF_score_pairs':TF_rows,'native_TF_score_pairs':len(native_scores),'actual_policy_metrics':metrics,
            'shortlist_policy_ids':shortlist,'diagnostic_policy_id':diagnostic,'all_policy_bytes_bound_before_calibration':True,
            'raw_nuisance_control_recomputed_from_all_native_BF16_C_T_states':True,
            'offline_verification_limit':'Actual fixed-vector BF16 application, residual raw nuisance control and sparse-record consistency verified; public SAE matrices are not bundled, so encoder arithmetic, full decoder columns/latent nuisance means and oracle decoded vectors are supported by pinned runtime source/SHA assertions rather than recomputed CPU matrix multiplication.',
            **completed_checkpoint(study,'fit_train')}
    save('fit_train_evidence_audit.json',result);wrong_donor_diagnostic();return result

def wrong_donor_diagnostic():
    folder=ROOT/'results/ct_or_clear_9b_aligned_sae_20261119/verified_remote/run/fit_train';out={}
    for path in sorted(folder.glob('*/decomposition.jsonl')):
        cases=[]
        for row in load_rows(path):
            if row['decomposition_label']!='wrong_world_C_different_gold_same_N':continue
            answer=parse_response(row['response'])
            cases.append({'world_id':row['world_id'],'answer':str(answer),'donor_gold':row['donor_gold'],
                          'target_correct':row['grade']['outcome']=='correct','equals_donor_gold':answer==Fraction(row['donor_gold'])})
        out[path.parent.name]={'cases':cases,'equals_donor_gold':sum(c['equals_donor_gold'] for c in cases),'target_correct':sum(c['target_correct'] for c in cases)}
    result={'analysis':'descriptive_wrong_donor_answer_following','model_calls':0,'policy_selection_changed':False,'per_checkpoint':out,
            'limit':'Same direct wrong-donor interventions are repeated under K50/K100 with identical donor definitions; counts are not independent extra worlds. Donor-answer following supports a readout/answer-representation interpretation, not a proof of restored reasoning.'}
    save('wrong_donor_answer_following_diagnostic.json',result);return result

def panel_launch(stage):
    assert stage in ['calibration','final']
    study=ROOT/'results/ct_or_clear_9b_aligned_sae_20261119';run=study/'verified_remote/run';bundle=ROOT/'_workspace/ct_or_clear_9b_aligned_sae_20261119/bundle'
    preceding='fit_train' if stage=='calibration' else 'calibration'
    evidence=read(OUT/(preceding+'_evidence_audit.json'));assert evidence['status']=='PASS_complete_'+preceding
    path=study/f'proposed_{stage}_job.json';job=read(path)
    freeze_file=run/('fit_train/train_freeze.json' if stage=='calibration' else 'calibration/final_freeze.json');freeze=read(freeze_file)
    freeze_field='train_freeze' if stage=='calibration' else 'final_freeze'
    assert job[freeze_field+'_sha256']==sha(freeze_file) and freeze['root_protocol_sha256']==sha(bundle/'root_protocol_v2.json')
    assert freeze['frozen_before_calibration_input_release' if stage=='calibration' else 'policy_frozen_before_final_input_release']
    policies=freeze['shortlist' if stage=='calibration' else 'policies'];assert len(policies)<=2
    n=96*(1+len(policies)*(1 if stage=='calibration' else 7))
    assert job['stage']==stage and job['maximum_new_generations']==n and job['maximum_new_TF_forwards']==0
    assert job['expected_ledger']==read(run/'ledger.json')==evidence['physical_ledger_after'] and job['original_allocation_start_unix']==1795100019.354435
    for key,file in [('plan_sha256','baseline_plan.json'),('source_manifest_sha256','source_manifest.json'),('root_protocol_sha256','root_protocol_v2.json'),('code_sha256','worker.py')]:assert job[key]==sha(bundle/file)
    bankfile=BANK/('calibration_dataset.json' if stage=='calibration' else 'locked_final_dataset.json')
    assert job['dataset_sha256']==sha(bankfile)
    for policy in policies:
        assert policy['vector_sha256']==sha(study/'verified_remote'/policy['vector_file']) and policy['contrasts_sha256']==sha(study/'verified_remote'/policy['contrasts_file'])
    result={'status':'PASS_'+stage+'_launch','audit_release':True,'stage':stage,'job_sha256':sha(path),
            'plan_sha256':job['plan_sha256'],'source_manifest_sha256':job['source_manifest_sha256'],'root_protocol_sha256':job['root_protocol_sha256'],
            'worker_sha256':job['code_sha256'],'source_preceding_evidence_audit_sha256':sha(OUT/(preceding+'_evidence_audit.json')),
            'policy_freeze_sha256':sha(freeze_file),'policy_ids':[p['policy_id'] for p in policies],'dataset_sha256':sha(bankfile),
            'maximum_new_generations':n,'maximum_new_TF_forwards':0,'expected_start_ledger':job['expected_ledger'],
            'expected_end_ledger':{'generations':job['expected_ledger']['generations']+n,'TF_forwards':job['expected_ledger']['TF_forwards']},
            'original_allocation_start_unix':1795100019.354435,'no_refitting_or_new_policy_selection':stage=='final',
            **completed_checkpoint(study,preceding)}
    save(stage+'_launch_approval.json',result);return result

def panel_actual(stage):
    import numpy as np
    assert stage in ['calibration','final']
    study=ROOT/'results/ct_or_clear_9b_aligned_sae_20261119';remote=study/'verified_remote';run=remote/'run';folder=run/stage
    data=read(BANK/('calibration_dataset.json' if stage=='calibration' else 'locked_final_dataset.json'))
    cases={c['case_id']:c for c in data['cases']};worlds={w['world_id']:w for w in data['worlds']};tok=read(run/'tokenizer_receipt.json')
    freeze_file=run/('fit_train/train_freeze.json' if stage=='calibration' else 'calibration/final_freeze.json');freeze=read(freeze_file)
    policies=freeze['shortlist' if stage=='calibration' else 'policies'];assert len(policies)<=2
    complete=read(folder/'complete.json');jobpath=run/f'configs/{stage}/job.json';job=read(jobpath);go=read(run/f'configs/{stage}/GO.json')
    assert go['job_sha256']==sha(jobpath) and go['audit_release_sha256']==sha(OUT/(stage+'_launch_approval.json')) and go['root_release'] and go['audit_release']
    assert job[('train' if stage=='calibration' else 'final')+'_freeze_sha256']==sha(freeze_file)
    baseline=load_rows(folder/'baseline.jsonl');native={r['case_id']:r for r in baseline};assert len(native)==len(baseline)==96 and set(native)==set(cases)
    prompts=read(folder/'prompts.json');assert set(prompts)==set(cases)
    for row in baseline:
        c=cases[row['case_id']];verify_response(row,c,tok['stop_token_ids']);assert not row['edit_requested'] and not row['actual_edits']
        p=prompts[c['case_id']];prompt_anchor_check(p,c);assert row['prompt_tokens']==len(p['input_ids'])
    all_metrics=[];policies_byid={p['policy_id']:p for p in policies};before_by_case={};controls=['SAE_fixed'] if stage=='calibration' else ['SAE_fixed','zero_identity','reverse_SAE','norm_matched_fixed_raw','random_SAE_seed17','random_SAE_seed29','random_SAE_seed43']
    catalog=read(ROOT/'_workspace/ct_or_clear_9b_aligned_sae_20261119/bundle/SAE_catalog.json')['checkpoints']
    for policy in policies:
        pid=policy['policy_id'];sub=folder/pid;vp=remote/policy['vector_file'];assert sha(vp)==policy['vector_sha256']
        with np.load(vp) as z:sv=z['SAE_vector'].copy();raw=z['raw_vector'].copy();assert z['feature_ids'].tolist()==policy['feature_ids']
        dirs={'SAE_fixed':sv};dir_ids={'SAE_fixed':policy['feature_ids']}
        if stage=='final':
            meta=read(sub/'control_vector_metadata.json');cp=remote/meta['vector_archive']['file'];assert sha(cp)==meta['vector_archive']['sha256']
            with np.load(cp) as z:dirs={key:z[key].copy() for key in z.files}
            assert set(dirs)==set(controls) and meta['target_monitor_feature_ids']==policy['feature_ids']
            assert np.array_equal(dirs['SAE_fixed'],sv) and np.array_equal(dirs['reverse_SAE'],-sv) and not np.count_nonzero(dirs['zero_identity'])
            rv=np.zeros(4096,dtype=np.float32) if np.linalg.norm(raw)==0 or np.linalg.norm(sv)==0 else (raw*(float(np.linalg.norm(sv))/float(np.linalg.norm(raw)))).astype(np.float32)
            assert np.array_equal(dirs['norm_matched_fixed_raw'],rv)
            pool=np.setdiff1d(np.arange(65536,dtype=np.int32),np.asarray(policy['feature_ids'],dtype=np.int32))
            dir_ids={key:meta['directions'][key]['control_feature_ids'] for key in controls}
            for seed in [17,29,43]:
                key=f'random_SAE_seed{seed}';ids=np.random.default_rng(seed).choice(pool,size=len(policy['feature_ids']),replace=False).tolist()
                assert dir_ids[key]==ids and meta['directions'][key]['assigned_coefficients']==policy['coefficients']
                assert np.isclose(np.linalg.norm(dirs[key]),np.linalg.norm(sv),rtol=2e-6,atol=2e-6) or not meta['directions'][key]['norm_match_defined']
            assert dir_ids['zero_identity']==dir_ids['norm_matched_fixed_raw']==[] and dir_ids['SAE_fixed']==dir_ids['reverse_SAE']==policy['feature_ids']
        for control in controls:
            rr=load_rows(sub/('results.jsonl' if stage=='calibration' else control+'.jsonl'));actual={r['case_id']:r for r in rr}
            assert len(actual)==len(rr)==96 and set(actual)==set(cases)
            for row in rr:
                c=cases[row['case_id']];verify_response(row,c,tok['stop_token_ids'])
                assert row['policy_id']==pid and row['policy']==policy and row['control']==control and row['frozen_policy_sha256']==sha(freeze_file)
                assert row['original_target_monitor_feature_ids']==policy['feature_ids'] and row['control_feature_ids']==dir_ids[control]
                assert row['random_basis_ids']==(dir_ids[control] if control.startswith('random_') else None)
                check=actual_add_event(remote,row,dirs[control],policy['dose'],policy['feature_ids'],top_k=catalog[policy['checkpoint_id']]['top_k'])
                if check:
                    e=check['event'];event_position_check(e,row,policy,prompts[row['case_id']],tok['canonical_prefix_token_ids'])
                    index=(pid,row['case_id'])
                    if index in before_by_case:assert np.array_equal(before_by_case[index],check['before_bits'])
                    else:before_by_case[index]=check['before_bits'].copy()
                if control=='zero_identity':assert row['generated_ids']==native[row['case_id']]['generated_ids']
            independent=independent_policy_metrics(rr,baseline,policy,worlds)
            saved=read(sub/('metrics.json' if stage=='calibration' else control+'_metrics.json'));compare_metric(independent,saved)
            all_metrics.append({**independent,'control':control,'evaluation_roles':policy.get('evaluation_roles')})
    generated=96*(1+len(policies)*len(controls));expected={'generations':job['expected_ledger']['generations']+generated,'TF_forwards':job['expected_ledger']['TF_forwards']}
    assert complete['ledger']==expected and generated==job['maximum_new_generations']
    if stage=='calibration':
        final=read(folder/'final_freeze.json');assert final['source_train_freeze_sha256']==sha(freeze_file) and final['source_calibration_baseline_sha256']==sha(folder/'baseline.jsonl')
        eligible=sorted([m for m in all_metrics if m['primary_eligible']],key=lambda m:(-m['corrected_TSP_count'],-m['corrected_group_count'],policies_byid[m['policy_id']]['dose'],policies_byid[m['policy_id']]['layer'],m['policy_id']))
        main=policies_byid[eligible[0]['policy_id']] if eligible else {'kind':'identity'}
        assert final['main_policy']==main and final['policy_frozen_before_final_input_release'] and final['no_final_response_tuning']
        expected_policies=[]
        if eligible:expected_policies.append({**main,'evaluation_roles':['selected_main'],'source_policy_ids':[main['policy_id']]})
        diagnostic=freeze['diagnostic']
        if diagnostic is not None:
            def config(p):return (p['layer'],p['location'],p['dose'],p['checkpoint_id'],p['norm_cap_ratio'],p['vector_sha256'])
            same=next((p for p in expected_policies if config(p)==config(diagnostic)),None)
            if same is not None:same['evaluation_roles'].append('predefined_diagnostic');same['source_policy_ids']=sorted(set(same['source_policy_ids']+[diagnostic['policy_id']]))
            else:expected_policies.append({**diagnostic,'evaluation_roles':['predefined_diagnostic_only'],'source_policy_ids':[diagnostic['policy_id']]})
        assert final['policies']==expected_policies and complete['final_freeze_sha256']==sha(folder/'final_freeze.json')
    else:assert complete['frozen_policy_sha256']==sha(freeze_file) and complete['no_final_tuning'] and complete['controls']==controls
    good=lambda r:r['valid'] and r['grade']['outcome']=='correct'
    br=defaultdict(dict)
    for r in baseline:br[r['world_id']][r['role']]=r
    tsp=sorted(w for w,p in br.items() if good(p['control']) and p['trap']['valid'] and p['trap']['grade']['outcome']=='lure')
    result={'status':'PASS_complete_'+stage,'physical_ledger_after':complete['ledger'],'native_inputs':96,'actual_policy_count':len(policies),'controls_per_policy':len(controls),
            'unobserved_original_reserved_generations':18,'verified_recovered_generation_rows_through_stage':complete['ledger']['generations']-18,
            'total_new_generations':generated,'native_accuracy_by_role':{role:sum(good(p[role]) for p in br.values()) for role in ROLES},
            'native_TSP_worlds':tsp,'native_TSP_count':len(tsp),'native_TSP_by_context':dict(Counter(worlds[w]['context_family_id'] for w in tsp)),
            'source_baseline_sha256':sha(folder/'baseline.jsonl'),'source_policy_freeze_sha256':sha(freeze_file),'all_actual_policy_metrics':all_metrics,
            'all_actual_fixed_vector_BF16_and_ordered_sparse_records_verified':True,'one_shot_before_states_equal_across_controls':stage=='final',
            'zero_control_IDs_equal_native':stage=='final','no_policy_retuning':stage=='final',**completed_checkpoint(study,stage)}
    if stage=='calibration':result['final_freeze_sha256']=sha(folder/'final_freeze.json');result['main_policy']=final['main_policy']
    save(stage+'_evidence_audit.json',result)
    if stage=='final':control_specificity_diagnostic()
    return result

def control_specificity_diagnostic():
    evidence=read(OUT/'final_evidence_audit.json');metrics={m['control']:m for m in evidence['all_actual_policy_metrics']}
    fixed=metrics['SAE_fixed'];same=[name for name,m in metrics.items() if name!='SAE_fixed' and m['corrected_worlds']==fixed['corrected_worlds']]
    run=ROOT/'results/ct_or_clear_9b_aligned_sae_20261119/verified_remote/run';freeze=read(run/'calibration/final_freeze.json');policy=freeze['policies'][0]
    values=load_rows(run/'final'/policy['policy_id']/'SAE_fixed.jsonl');by={r['world_id']:r for r in values if r['role']=='trap'}
    traps=[by[w] for w in fixed['native_TSP_worlds']]
    observed=[r['actual_edits'][0] for r in traps if r['actual_edits'] and r['actual_edits'][0]['latent_reencoded']]
    allzero=all(all(v==0 for v in e['selected_before']+e['selected_after']) for e in observed)
    result={'status':'PASS_control_specificity_observation','new_model_calls':0,'selection_changed':False,'main_policy':freeze['main_policy'],
            'tested_policy_role':policy['evaluation_roles'],'feature_ids':policy['feature_ids'],'native_TSP_count':fixed['native_TSP_count'],
            'fixed_corrected_worlds':fixed['corrected_worlds'],'controls_with_identical_corrected_world_set':same,
            'native_total_correct':fixed['native_total_correct'],'fixed_total_correct':fixed['actual_total_correct'],
            'fixed_losses_by_role':fixed['loss_count_by_role'],'fixed_gain_count':fixed['gain_count'],
            'fixed_joint_T_C_CF_corrected_worlds':fixed['joint_T_C_CF_corrected_worlds'],'all_TSP_selected_latents_observed':len(observed)==len(traps),
            'observed_TSP_count':len(observed),'selected_latents_all_before_after_zero':allzero,
            'TSP_states_with_nonzero_actual_hidden_displacement':sum(e['actual_delta_norm']>0 for e in observed),
            'specific_SAE_feature_causal_efficacy_established':False,
            'interpretation':'A real hidden-state perturbation and one TSP correction were observed, but the selected latent stayed0, opposite/random controls corrected the same world, jointCF correction was absent and total accuracy decreased. This does not establish a causal correction by feature16701.'}
    save('final_control_specificity_diagnostic.json',result);return result

def safe_transport_inventory():
    """Explicit replay transport allowlist, excluding all raw client readbacks."""
    study=ROOT/'results/ct_or_clear_9b_aligned_sae_20261119';paths=set()
    for base in [study/'transport',study/'transport/epoch2']:
        paths.update(p for p in (base/'snapshots').rglob('*') if p.is_file() and p.suffix in ['.json','.jsonl'])
        paths.update(base.glob('*.ack.json'));paths.update((base/'stream_index_history').glob('*.json'))
        for name in ['latest_stream_index.json','final_stream_index.json']:
            if (base/name).is_file():paths.add(base/name)
    loss=study/'epoch1_loss_snapshot';mf=read(loss/'manifest.json');paths.add(loss/'manifest.json')
    for name,proof in mf.items():
        p=loss/name;assert p.resolve().is_relative_to(loss.resolve()) and p.stat().st_size==proof['bytes'] and sha(p)==proof['sha256']
        paths.add(p)
    paths.update(p for p in (OUT/'loss_epoch1').iterdir() if p.is_file())
    for name in ['runtime_loss_event.json','runtime_loss_probe_1.json','runtime_loss_probe_2.json','owned_stop_command_receipt.json']:
        if (study/name).is_file():paths.add(study/name)
    paths.add(study/'verified_remote/status.json')
    paths.add(OUT/'protected_upstream_archive_preservation_audit.json')
    denied={'access_token','refresh_token','authorization','api_key','upload_url','upload_headers','proxy_token','kernel_token','cookie','cookies'}
    def safe(obj,p):
        if isinstance(obj,dict):
            for key,value in obj.items():
                assert not (key.casefold() in denied and value),('Private transport field',p,key)
                safe(value,p)
        elif isinstance(obj,list):
            for value in obj:safe(value,p)
    for p in paths:
        assert p.is_file() and p.resolve().is_relative_to(ROOT.resolve())
        assert not any(part.startswith('private_') for part in p.relative_to(ROOT).parts)
        if p.suffix=='.json':safe(read(p),p)
        elif p.suffix=='.jsonl':
            for row in load_rows(p):safe(row,p)
    result={'scope':'Exact safe transport, epoch1 loss and resource-input files needed by the CPU audit; canonical NPZ tensors live once under verified_remote/run and are packaged separately.',
            'files':[{'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(paths)]}
    save('safe_transport_dependency_manifest.json',result);return result

def resource_and_transport_actual():
    import numpy as np
    study=ROOT/'results/ct_or_clear_9b_aligned_sae_20261119';remote=study/'verified_remote';run=remote/'run'
    final=read(OUT/'final_evidence_audit.json');assert final['status']=='PASS_complete_final'
    ledger=read(run/'ledger.json');assert ledger==read(run/'final/complete.json')['ledger']=={'generations':2460,'TF_forwards':520}
    paths=[run/'qa/results.jsonl',run/'recovery1_qa/results.jsonl',run/'discovery/baseline.jsonl',run/'raw/results.jsonl',run/'calibration/baseline.jsonl',run/'final/baseline.jsonl']
    paths+=list((run/'fit_train').glob('*/decomposition.jsonl'))+list((run/'fit_train').glob('*/train_dose*.jsonl'))+list((run/'final').glob('*/*.jsonl'))
    verified_generations=sum(len(load_rows(p)) for p in paths);assert verified_generations==2442 and verified_generations+18==ledger['generations']
    TFpairs=len(load_rows(run/'fit_train/native_secondary_scores.jsonl'))+sum(len(load_rows(p)) for p in (run/'fit_train').glob('*/individual_TF.jsonl'))
    assert 8+2*TFpairs==ledger['TF_forwards']
    old_index=read(OUT/'loss_epoch1/index_0041.json');assert len(old_index['batches'])==41 and old_index['batches'][-1]['batch_id']=='0040_raw_complete'
    new_index_path=study/'transport/epoch2/final_stream_index.json';new_index=read(new_index_path)
    live_latest=read(study/'transport/epoch2/latest_stream_index.json')
    assert (not live_latest.get('batches') or new_index==live_latest) and new_index['batches'][-1]['batch_id'].endswith('final_complete')
    immutable={};confirmed=0;received_without_originalACK=0;manifest_files=0;last_old_ledger={'generations':0,'TF_forwards':0}
    for epoch,base,entries in [(1,study/'transport',old_index['batches'][:40]),(2,study/'transport/epoch2',new_index['batches'])]:
        previous={'generations':0,'TF_forwards':0} if epoch==1 else {'generations':968,'TF_forwards':4}
        for ordinal,item in enumerate(entries):
            batch=item['batch_id'];assert int(batch.split('_',1)[0])==ordinal
            assert 0<=item['primary_since_previous_ACK']<=50
            snapshot=base/'snapshots'/batch;manifest=read(snapshot/'checkpoint_manifest.json')
            assert hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()==item['manifest_sha256']
            ackpath=base/(batch+'.ack.json')
            if ackpath.exists():
                ack=read(ackpath);assert ack['locally_verified'] and ack['archive_sha256']==item['archive_sha256'];confirmed+=1
            else:
                assert epoch==1 and batch=='0039_raw';received_without_originalACK+=1
                assert read(OUT/'raw_partial_loss_evidence_audit.json')['received_last25_archive_CRC_and_all_manifest_SHA_verified']
            step=read(snapshot/'run/ledger.json');assert step['generations']-previous['generations']==item['primary_since_previous_ACK']
            assert step['TF_forwards']>=previous['TF_forwards'];previous=step
            new_npz=0
            for name,proof in manifest.items():
                p=snapshot/name if (snapshot/name).exists() else remote/name
                assert p.stat().st_size==proof['bytes'] and sha(p)==proof['sha256'],(epoch,batch,name)
                manifest_files+=1
                if name.endswith('.npz'):
                    assert name not in immutable,'Restored immutable tensor redundantly marked new or overwritten'
                    immutable[name]=proof;new_npz+=1
            assert new_npz==item['new_immutable_NPZ_files']
        if epoch==1:last_old_ledger=previous;assert previous=={'generations':950,'TF_forwards':4}
        else:assert previous==ledger
    assert received_without_originalACK==1 and sum(x['primary_since_previous_ACK'] for x in old_index['batches'][:40])==950
    assert sum(x['primary_since_previous_ACK'] for x in new_index['batches'])==1492
    actual_npz={p.relative_to(remote).as_posix():p for p in run.rglob('*.npz')}
    assert set(actual_npz)==set(immutable)
    for name,p in actual_npz.items():
        assert sha(p)==immutable[name]['sha256']
        with np.load(p,allow_pickle=False) as z:assert all(np.isfinite(z[key]).all() for key in z.files)
    source=ROOT/'_workspace/ct_or_clear_9b_aligned_sae_20261119/bundle'
    for name,proof in read(source/'source_manifest.json').items():assert sha(source/name)==proof['sha256']
    cleanup=read(study/'owned_runtime_cleanup.json');assert cleanup['owned_assignment_release_verified'] and not cleanup['after_owned_assignment_active']
    assert cleanup['original_allocation_start_unix']==1795100019.354435 and cleanup['final_ledger']==ledger
    elapsed=cleanup['post_cleanup_probe_unix']-1795100019.354435
    assert 0<elapsed<14400 and cleanup['under_original_4h_cap'] and abs(elapsed-cleanup['elapsed_until_release_check_seconds'])<1e-6
    assert cleanup['verified_ACK_count']==len(new_index['batches']) and cleanup['final_stream_index_sha256']==sha(new_index_path)
    assert cleanup['owned_endpoint_sha256']==read(study/'recovery1_allocation_receipt.json')['owned_endpoint_sha256']
    if cleanup['stop_not_issued']:
        assert cleanup['termination_cause']=='unknown'
    else:
        stop=read(study/'owned_stop_command_receipt.json');assert stop['CLI_exit_code']==0 and stop['owned_session_alias']==cleanup['owned_session_alias']
    safe_manifest=safe_transport_inventory()
    result={'status':'PASS_final_resource_and_transport','conservative_physical_ledger':ledger,'verified_recovered_actual_generation_rows':verified_generations,
            'unobserved_original_reserved_generations':18,'unrecovered_original_outputs_in_scientific_metrics':0,'independently_counted_additional_LLM_TF_forwards':8+2*TFpairs,
            'epoch1_received_batches':40,'epoch1_confirmed_ACK_batches':39,'epoch1_received_without_confirmed_historical_ACK_batches':1,
            'epoch1_unrecovered_metadata_only_batch':'0040_raw_complete','epoch2_received_ACK_batches':len(new_index['batches']),
            'all_received_manifest_file_SHA_checks':manifest_files,'all_unique_canonical_NPZ_files':len(immutable),
            'received_NPZ_reused_without_rewriting_or_zero_placeholder_encoding':True,
            'checkpoint_CRC_scope':'Collector CRC/SHA attestations preserved in ACKs; all retained payload SHA independently rehashed. The unACKed0039 ZIP was also independently CRC-tested. Deleted past ZIP bodies are not claimed to have been CRC-replayed.',
            'original_allocation_start_unix':1795100019.354435,'elapsed_seconds_until_authenticated_owned_absence':elapsed,
            'under_original_4h_cap':True,'owned_assignment_release_verified':True,'operator_stop_issued':not cleanup['stop_not_issued'],
            'observed_cleanup_cause':cleanup['termination_cause'],'source_cleanup_receipt_sha256':sha(study/'owned_runtime_cleanup.json'),
            'source_final_index_sha256':sha(new_index_path),'safe_transport_dependency_manifest_sha256':sha(OUT/'safe_transport_dependency_manifest.json'),
            'live_latest_index_matches_authoritative_final_readback':live_latest==new_index,
            'safe_transport_dependency_files':len(safe_manifest['files']),'scientific_source_and_all_old_observed750_raw_rows_preserved':True}
    save('final_resource_and_transport_audit.json',result);return result

def verify_frozen_snapshot():
    base=Path(__file__).resolve().parent;manifest=read(base/'manifest.json')
    assert manifest['CPU_only'] and manifest['model_or_service_calls']==0
    for item in manifest['files']:
        p=(base/item['path']).resolve();assert p.is_relative_to(base) and p.stat().st_size==item['bytes'] and sha(p)==item['sha256']
    return {'status':'PASS_frozen_snapshot_bytes','files':len(manifest['files']),'snapshot_manifest_sha256':sha(base/'manifest.json'),'model_or_service_calls':0}

if __name__=='__main__':
    actions={'data':data_audit,'classes':output_classes,'protocol':protocol_audit,'modules':module_review,'initial':initial_source_audit,'qa-launch':qa_launch,'actual-qa':actual_qa,'discovery-launch':discovery_launch,'discovery':discovery_actual,'raw-launch':raw_launch,'raw':raw_actual,'raw-loss':raw_loss_partial,'restore':recovery_restore_audit,'recovery-qa-launch':recovery_qa_launch,'recovery-qa':recovery_actual_qa,'raw-resume-launch':raw_resume_launch,'fit-launch':fit_launch,'fit':fit_actual,'cal-launch':lambda:panel_launch('calibration'),'cal':lambda:panel_actual('calibration'),'final-launch':lambda:panel_launch('final'),'final':lambda:panel_actual('final'),'resources':resource_and_transport_actual,'verify-frozen':verify_frozen_snapshot}
    actions['preflight']=lambda:[data_audit(),output_classes(),protocol_audit(),initial_source_audit()]
    actions['qa-all']=lambda:[actual_qa(),raw_loss_partial(),recovery_restore_audit(),recovery_actual_qa()]
    p=argparse.ArgumentParser();p.add_argument('action',choices=actions)
    p.add_argument('--workspace-root',type=Path,default=ROOT,help='Required when this source is stored inside the frozen_snapshot directory')
    p.add_argument('--replay-output',type=Path,help='Write independently recomputed, equal-to-frozen receipts here; never overwrite frozen inputs')
    args=p.parse_args();ROOT=args.workspace_root.resolve();OUT=ROOT/'results/ct_or_aligned_steering_audit_20261119/v2';BANK=ROOT/'experiments/assets/ct_or_clear_workrate_balanced_v2_20261119'
    REPLAY_OUTPUT=args.replay_output.resolve() if args.replay_output else None
    print(json.dumps(actions[args.action](),ensure_ascii=True))
