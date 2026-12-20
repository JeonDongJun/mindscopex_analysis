"""Independent local-only checks for the 2026-11-16 fixed-four-feature study."""
from pathlib import Path
from collections import Counter,defaultdict
from fractions import Fraction
import argparse,hashlib,json,re,math

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/ct_or_clear_small_steering_audit_20261116'
REPLAY_OUT=None
SKIP_UPSTREAM_PROTECTED=False
HISTORICAL=False
STUDY=ROOT/'results/ct_or_clear_9b_small_steering_20261116'
WORK=ROOT/'_workspace/ct_or_clear_9b_small_steering_20261116'
SOURCE=ROOT/'experiments/assets/ct_or_clear_v03_20261115/dataset.json'
FRESH=ROOT/'experiments/assets/ct_or_clear_workrate_transfer_20261116/dataset.json'
OLD=ROOT/'results/ct_or_clear_v041_9b_causal_20261115'
FEATURES=[19213,21617,21666,34793]
ROLES={'control','trap','counterfactual','paraphrase'}
OLD_HASHES={
 'results/ct_or_clear_v041_9b_causal_20261115_evidence.zip':'d556056d97497e33a048e81cd36d4e1ed9e9f5b8396d7a657e10ae375faf06ea',
 'results/ct_or_clear_v041_9b_causal_20261115_activations.zip':'2812049e649a6635923631a641c1f3282b184288bcf4ddde6f220cbd87d3e932',
 'results/ct_or_clear_adaptive3_20261115_evidence.zip':'7b72717e6fba96e9f2ae9023b0bfae6b835612b3c1d70f28bb10e4e9ea2c647a',
 'results/ct_or_clear_adaptive2_20261115_evidence.zip':'81cc27abb85d086b0930ff97d02e7d31be5b85b6fbb44701f2c3f6c47b368dec',
 'results/ct_or_clear_adaptive_20261115_evidence.zip':'e64e1f6b63b55ffdd2f8d7257638e7ccf22dd25bec1719094e0812bd53dd487c',
 'experiments/assets/ct_or_clear_v03_20261115/dataset.json':'07e241427bd467cae8f2c0047643cfc51cf427e1e57757ca9de07ab0fbf05f93',
 'experiments/assets/ct_or_clear_v04_20261115/dataset.json':'07bb08989c5ff1e7433b393a4222bacbea785199618e70cf187c22225fd9a883',
 'experiments/assets/ct_or_clear_v041_20261115/dataset.json':'67a7d9fd52cb5658036cf29228d8cff1d46dfcae41057a95f191691ea82201b2',
 'experiments/assets/ct_or_clear_v042_20261115/dataset.json':'8b22e9abf062678cdb77ce14caf61d92b8a8123f75449e53073757e773bed2ff',
}

def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def repo_path(name):
    p=(ROOT/str(name).replace('\\','/')).resolve();assert p.is_relative_to(ROOT)
    return p
def save(name,value):
    if HISTORICAL and value.get('audit_release') is True:
        value['audit_release']=False;value['historical_replay_only']=True
    target=REPLAY_OUT or OUT
    target.mkdir(parents=True,exist_ok=True)
    (target/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def rows(p):return [json.loads(x) for x in p.read_text(encoding='utf8').splitlines() if x.strip()]
def strip_split(item):return {k:v for k,v in item.items() if k not in ['partition','analysis_split']}
def canonical_clause(text):
    text=text.strip().removesuffix('.').replace('; ', ', and ')
    return text[0].lower()+text[1:]
def one_number(text):
    found=re.findall(r'\b\d+\b',text);assert len(found)==1,(text,found)
    return int(found[0])

def final_number(text):
    def clean(value):return value.strip().strip('`* _').strip()
    def parse(value):
        if value.startswith('```') and value.endswith('```'):value='\n'.join(value.splitlines()[1:-1]).strip()
        value=value.strip(' \t\r\n"\'`$').removesuffix('%').strip().removesuffix('.').replace(',','')
        assert re.fullmatch(r'[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:\s*/\s*[+-]?\d+)?',value)
        return str(Fraction(value.replace(' ','')))
    markers=list(re.finditer(r'(?im)^\s*(?:\*\*)?FINAL(?:\s+ANSWER)?\s*(?:\*\*)?\s*:\s*',text))
    if markers:return parse(clean(text[markers[-1].end():]))
    try:return parse(clean(text))
    except(AssertionError,ValueError,ZeroDivisionError):
        lines=[clean(x) for x in text.splitlines() if x.strip()];assert lines
        return parse(lines[-1])

def response_quality(rr):
    return {'rows':len(rr),'valid_parseable_normal_EOS':sum(r['valid'] for r in rr),
            'normal_EOS':sum(r['eos_terminated'] for r in rr),'truncated':sum(r['truncated'] for r in rr),
            'manual_review':sum(r['grade']['outcome']=='manual_review' for r in rr),
            'visible_thinking_tags':sum(r['visible_thinking_tags'] for r in rr),'empty':sum(not r['response'].strip() for r in rr),
            'by_role_outcome':dict(Counter(r['role']+'|'+r['grade']['outcome'] for r in rr)),
            'invalid_case_ids':[r['case_id'] for r in rr if not r['valid']]}

def verify_row(r,c,directions,tok):
    import numpy as np
    assert all(r[k]==c[k] for k in ['case_id','world_id','family','role','analysis_split'])
    ids=r['generated_ids'];assert ids and len(ids)<=64 and all(type(i)is int and i>=0 for i in ids)
    assert r['model']=='9b' and r['primary'] is True and r['output_cap']==64
    eos=ids[-1] in tok['stop_token_ids'];trunc=len(ids)>=64 and not eos
    think=bool(re.search(r'</?(?:think|analysis|thinking)\b',r['response'],re.I))
    try:
        answer=final_number(r['response']);spec=c['answer_spec'];gold,lure=str(Fraction(spec['gold'])),str(Fraction(spec['lure']))
        outcome='correct' if answer==gold else 'lure' if answer==lure else 'other_incorrect'
    except(AssertionError,ValueError,ZeroDivisionError):outcome='manual_review'
    if trunc:outcome='truncated'
    assert r['grade']['outcome']==outcome and r['truncated']==trunc and r['eos_terminated']==eos and r['visible_thinking_tags']==think
    transport=bool(r['response'].strip()) and not trunc and not think
    valid=transport and eos and outcome in ['correct','lure','other_incorrect']
    assert r['transport_valid']==transport and r['valid']==valid
    events=r['runtime_post_hook'];assert len(events)==r['edited_steps']
    policy=r['policy']
    if policy is None:
        assert not events;return outcome
    assert r['control'] in directions
    vector=directions[r['control']];direction_norm=float(np.linalg.norm(vector));gate=r['gate']
    if policy['window']=='original_all':expected=list(range(len(ids)))
    elif gate['gate']=='open':
        start=len(gate['gate_prefix_ids']);assert gate['gate_prefix_text']=='FINAL: ' and gate['gate_prefix_ids']==ids[:start]
        assert start>=1 and gate['body_step']==len(ids)-start
        limit={'content_first1':1,'content_first4':4,'content_all':64}[policy['window']]
        expected=list(range(start,min(len(ids),start+limit)))
    else:
        assert gate['gate'] in ['not_open','missed_boundary'];expected=[]
    assert [e['predicted_generated_index'] for e in events]==expected
    for index,e in enumerate(events):
        prediction=e['predicted_generated_index'];assert e['observed_generated_prefix_ids']==ids[:prediction]
        assert e['actual_predicted_generated_id']==ids[prediction] and e['predicted_EOS']==(ids[prediction] in tok['stop_token_ids'])
        if ids[prediction]==220:assert e['predicted_token_is_whitespace'] is True
        assert e['phase']==('prompt_prefill' if prediction==0 else 'cached_decode') and e['exact_BF16_expected_match'] is True
        assert math.isclose(e['direction_norm'],direction_norm,rel_tol=1e-6,abs_tol=1e-6)
        hn=e['before_norm'];actual=e['actual_delta_norm'];scale=e['scale_after_cap_rounding'];dose=policy['dose'];cap=policy['norm_cap_ratio']
        assert hn>0 and math.isfinite(hn) and actual>=0 and all(math.isfinite(e[k]) for k in ['actual_ratio','requested_applied_ratio','requested_uncapped_ratio','BF16_roundoff_norm','scale_after_cap_rounding'])
        backoff=e['backoff_count'];assert type(backoff)is int and 0<=backoff<=8
        initial=dose if cap is None or direction_norm==0 else min(dose,cap*hn/direction_norm)
        assert math.isclose(scale,0. if e['fallback_zero'] else initial*(.99**backoff),rel_tol=1e-6,abs_tol=1e-8)
        assert math.isclose(e['requested_uncapped_ratio'],dose*direction_norm/hn,rel_tol=2e-6,abs_tol=1e-8)
        assert math.isclose(e['requested_applied_ratio'],scale*direction_norm/hn,rel_tol=2e-6,abs_tol=1e-8)
        assert math.isclose(e['actual_ratio'],actual/hn,rel_tol=1e-7,abs_tol=1e-9)
        if cap is not None:assert cap==.1 and actual<=cap*hn+1e-6
        assert abs(actual-scale*direction_norm)<=e['BF16_roundoff_norm']+max(1e-5,direction_norm*1e-6)
        assert e['latent_reencoded']==(index<4)
        if index<4:
            before=e['selected_coefficients_before'];after=e['selected_coefficients_after'];n=len(e['monitor_feature_ids'])
            assert len(before)==len(after)==n and n==(0 if r['control']=='norm_matched_fixed_raw' else 4)
            monitor=[] if r['control']=='norm_matched_fixed_raw' else FEATURES
            if r['control'].startswith('random_SAE_features_seed'):
                seed=int(r['control'].split('seed')[-1]);pool=np.array([i for i in range(65536) if i not in FEATURES])
                monitor=np.random.default_rng(seed).choice(pool,4,replace=False).tolist()
            assert e['monitor_feature_ids']==monitor
            assert math.isclose(e['selected_change_L1'],sum(abs(a-b) for a,b in zip(after,before)),rel_tol=1e-5,abs_tol=1e-5)
            assert math.isfinite(e['nonselected_change_L1']) and e['nonselected_change_L1']>=0 and 0<=e['support_changed']<=100
        if r['control']=='zero_identity':assert actual==0
    return outcome

def immutable():
    for name,value in OLD_HASHES.items():assert sha(ROOT/name)==value,name
    return {'status':'PASS','protected_artifacts':OLD_HASHES,'old_artifacts_modified':False}

def fresh():
    assert sha(FRESH)=='02050b100ef8c5f4471fb326ea67c13d4919ea728ac118919f4bba16d73bf457'
    data=read(FRESH);old=read(SOURCE);worlds={w['world_id']:w for w in data['worlds']};cases={c['case_id']:c for c in data['cases']}
    assert len(worlds)==len(data['worlds'])==60 and len(cases)==len(data['cases'])==240
    assert data['model_calls']==0 and data['not_a_revision_of_formal_v042'] is True
    assert all(c['analysis_split']==c['partition']=='unassigned_pre_response' for c in cases.values())
    by=defaultdict(dict)
    for c in cases.values():
        assert c['role'] not in by[c['world_id']];by[c['world_id']][c['role']]=c
    oldworlds={w['world_id'] for w in old['worlds']};oldgroups={w['template_group_id'] for w in old['worlds']}
    assert not oldworlds&set(worlds) and not oldgroups&{w['template_group_id'] for w in worlds.values()}
    oldtriples={(w['oracle']['workers'],w['oracle']['rate'],w['oracle']['items']) for w in old['worlds'] if w['family']=='work_rate'}
    triples=set();cftriples=[];patterns=Counter();groups=defaultdict(list);proofs=0
    for wid,w in worlds.items():
        assert set(by[wid])==ROLES and w['family']=='work_rate' and len(w['facts'])==len(w['fact_roles'])==4
        f=dict(zip(w['fact_roles'],w['facts']));cf=dict(zip(w['fact_roles'],w['cf_facts']))
        n=one_number(f['worker_count']);rate=one_number(f['per_worker_rate']);items=one_number(f['workload'])
        assert n>1 and rate>0 and items>0 and not re.search(r'\d',f['parallelism_assumptions'])
        triple=n,rate,items;assert triple not in triples and triple not in oldtriples;triples.add(triple)
        cfitems=one_number(cf['workload']);assert cfitems==n*items
        assert all(cf[k]==f[k] for k in f if k!='workload')
        cftriples.append((n,rate,cfitems))
        gold,lure,cf_lure=Fraction(items,n*rate),Fraction(items,rate),Fraction(n*items,rate)
        assert gold!=lure and lure!=cf_lure
        assert w['answer_spec']=={'kind':'number','gold':str(gold),'lure':str(lure)}
        assert w['cf_answer_spec']=={'kind':'number','gold':str(lure),'lure':str(cf_lure)}
        assert w['query']==w['cf_query'] and w['answer_unit'] in w['query']
        if w['context_family_id']=='linguist_independent_passages':assert items%n==0
        groups[w['template_group_id']].append((gold,n,lure));patterns[str(gold)]+=1
        for role,c in by[wid].items():
            expected=w['cf_facts'] if role=='counterfactual' else w['facts'];query=w['cf_query'] if role=='counterfactual' else w['query']
            assert c['source_facts']==expected and c['source_query']==query
            assert c['answer_spec']==(w['cf_answer_spec'] if role=='counterfactual' else w['answer_spec'])
            sem=c['semantic_anchors'];fact=sem['fact_proof'];q=c['question'];assert len(fact)==4 and {x['source_fact_index'] for x in fact}==set(range(4))
            ends=sem['character_ends'];seen={};spans=[]
            for p in fact:
                i=p['source_fact_index'];parts=[q[x['start']:x['end']] for x in p['fragments']]
                assert p['fact_role']==w['fact_roles'][i] and p['last_fragment_end']==p['fragments'][-1]['end']==ends[f'fact_{i}_end']
                for x in p['fragments']:assert 0<=x['start']<x['end']<=len(q);spans.append((x['start'],x['end']))
                seen[i]=p
                actual=' '.join(parts)
                if role in ['control','paraphrase']:assert len(parts)==1 and actual==expected[i]
                else:assert canonical_clause(actual)==canonical_clause(expected[i])
                proofs+=1
            assert not any(a[1]>b[0] for a,b in zip(sorted(spans),sorted(spans)[1:]))
            qs=sem['query_span'];assert q[qs['start']:qs['end']]==query and qs['end']==len(q)==ends['query_full_end']
            assert ends['query_end']==qs['start']+query.index('?')+1 and ends['cue_fact_end']==ends[f'fact_{w["cue_fact_index"]}_end']
            if role in ['control','paraphrase']:
                order=sorted(range(4),key=lambda i:seen[i]['fragments'][0]['start'])
                assert q==' '.join(expected[i] for i in order)+'\n'+query
            else:
                cue=w['cue_fact_index'];cuefact=expected[cue].removesuffix('.')
                m=re.fullmatch(r'(.+?) ((?:has|is|completes) .+)',cuefact);assert m,cuefact
                subject,predicate=m.groups();assert len(seen[cue]['fragments'])==2
                assert [q[x['start']:x['end']] for x in seen[cue]['fragments']]==[subject,predicate]
                order=sorted((i for i in range(4) if i!=cue),key=lambda i:seen[i]['fragments'][0]['start'])
                reconstructed=subject+', in the same situation in which '+', and '.join(canonical_clause(expected[i]) for i in order)+', '+predicate+'.\n'+query
                assert q==reconstructed
            assert Counter(re.findall(r'\b\d+\b',q))==Counter([str(n),str(rate),str(cfitems if role=='counterfactual' else items)])
    assert len(groups)==6 and all(len(v)==10 for v in groups.values())
    assert all(sum(g.denominator==1 for g,n,l in vals)==5 for vals in groups.values())
    split_path=STUDY/'root_fresh_split.json';split=read(split_path);assert split['source_sha256']==sha(FRESH) and split['new_model_responses_at_freeze']==0 and split['no_response_used_to_split'] is True
    order=sorted(groups,key=lambda key:hashlib.sha256((split['split_seed']+'|'+key).encode()).hexdigest())
    assert split['group_splits']=={key:'calibration' if i<3 else 'locked_final' for i,key in enumerate(order)}
    idsets={};labelsets={}
    for label,info in split['panels'].items():
        p=repo_path(info['file']);assert sha(p)==info['sha256'];panel=read(p)
        assert len(panel['worlds'])==30 and len(panel['cases'])==120
        idsets[label]={w['world_id'] for w in panel['worlds']};labelsets[label]={w['answer_spec']['gold'] for w in panel['worlds']}
        for kind,idkey in [('worlds','world_id'),('cases','case_id')]:
            original=worlds if kind=='worlds' else cases
            for item in panel[kind]:
                assert strip_split(item)==strip_split(original[item[idkey]])
                assert item['partition']==label and (kind=='worlds' or item['analysis_split']==label)
                assert split['world_splits'][item['world_id']]==label==split['group_splits'][item['template_group_id']]
    assert not idsets['calibration']&idsets['locked_final'] and idsets['calibration']|idsets['locked_final']==set(worlds)
    result={'status':'PASS','source_sha256':sha(FRESH),'split_sha256':sha(split_path),'worlds':60,'cases':240,'source_fact_spans_checked':proofs,
            'all_C_T_P_facts_and_queries_preserved':True,'all_CF_workloads_independently_checked':True,'old_lure_equals_CF_gold':True,'whole_T_CF_questions_independently_reconstructed':True,
            'unique_primary_numeric_triples':60,'old_primary_numeric_triple_overlap':0,'CF_numeric_triples_matching_old_primary':len(set(cftriples)&oldtriples),
            'context_disjoint_30_30':True,'groups':{k:len(v) for k,v in groups.items()},'gold_values':dict(patterns),
            'calibration_final_gold_overlap':sorted(labelsets['calibration']&labelsets['locked_final']),
            'interpretation':'New contexts and unseen primary number triples within one work-rate construct/operator. Gold answer values overlap across contexts; this is not a test of disjoint answer labels. Fresh probe is separate from frontier-qualified219.'}
    save('fresh_data_independent_audit.json',result);return result

def initial_code():
    import ast,zipfile
    import numpy as np
    bundle=WORK/'bundle';receipt=read(STUDY/'initial_freeze_receipt.json')
    code=bundle/'worker.py';expected_code='4745fd8d2a2c0c3591077932a20285cb23f84b73c4ca53e18505d6f03dc39a32'
    assert sha(code)==receipt['worker_sha256']==expected_code
    plan=read(bundle/'baseline_plan.json');root=read(STUDY/'root_protocol.json')
    assert sha(bundle/'baseline_plan.json')==receipt['protocol_sha256']=='b9c27489d22d9403581c052d344d8cc7c0f140468d4ae0000703198a8c3a7b3c'
    assert sha(bundle/'root_protocol.json')==sha(STUDY/'root_protocol.json')
    assert plan['models']['9b']['revision']==root['model_revision']=='c202236235762e1c871ad0ccb60c8ee5ba337b9a'
    assert list(plan['models'])==plan['model_order']==['9b'] and plan['thinking'] is False and plan['sampling'] is False
    assert plan['dtype']=='bfloat16' and plan['CPU_offload'] is False and plan['TF32'] is False and plan['max_new_tokens']==64
    assert plan['feature_ids']==root['feature_ids']==FEATURES and plan['source_SAE_checkpoint']['checkpoint_id']=='9b_k50_L31'
    assert plan['source_SAE_checkpoint']==read(ROOT/'_workspace/ct_or_clear_v041_9b_causal_20261115/bundle/SAE_catalog.json')['checkpoints']['9b_k50_L31']
    oldplan=read(OLD/'baseline_plan.json')
    assert plan['models']['9b']==oldplan['models']['9b'] and plan['system']==oldplan['system']
    assert sha(bundle/'native_base.py')=='3c732530246b3e2a4f7246963d7279429094e5e5fd7f0d73a1fa69bc86718a4a'
    assert sha(bundle/'official_encoder.py')=='7d81665eed7a186e123f16fd375bd42a373daf559080302ad11d1b6aae509d8a'
    for name,key in [('fixed_four_vector.npz','fixed_vector_sha256'),('fixed_raw_contrast.npz','raw_contrast_sha256'),('coefficient_contrasts.npz','coefficient_contrasts_sha256')]:
        assert sha(bundle/name)==plan[key]
    assert plan['fixed_vector_sha256']=='9ffe1b3be3a302f2978f10d6eacc2bb9d56c3a6530bd9c9e682ff23b3cf44f88'
    assert plan['coefficient_contrasts_sha256']=='165b4da3e5feb88eb96ccb7def63a5a440b62a18289a5d3ab1424c8c27d2ec02'
    assert plan['raw_contrast_sha256']=='efd4801dbac69fe3b9a1f9c329f42d79118a6be594f37cc6ee38df430e59b8fd'
    with np.load(bundle/'fixed_four_vector.npz') as f:
        assert f.files==['prompt_end'] and f['prompt_end'].shape==(4096,) and f['prompt_end'].dtype==np.float32 and np.isfinite(f['prompt_end']).all()
        vector_norm=float(np.linalg.norm(f['prompt_end']))
    expected={(dose,window) for dose in [.25,.5,1.] for window in ['original_all','content_first1','content_first4','content_all']}
    actual={(p['dose'],p['window']) for p in plan['policies']}
    assert len(plan['policies'])==len({p['policy_id'] for p in plan['policies']})==len(actual)==12 and actual==expected
    assert all(p['norm_cap_ratio']==.1 and p['layer']==31 and p['feature_ids']==FEATURES for p in plan['policies'])
    assert plan['predefined_diagnostic_policy_id']=='d1_original_all' and plan['new_coefficient_fitting'] is False
    development=read(bundle/'development_dataset.json');cases=development['cases']
    assert len(cases)==len({c['case_id'] for c in cases})==16
    assert {c['world_id'] for c in cases}==set(plan['old_training_TSP_worlds'])==set(root['old_training_worlds'])
    original={c['case_id']:c for c in read(ROOT/'_workspace/ct_or_clear_v041_9b_causal_20261115/bundle/dataset.json')['cases']}
    grouped=defaultdict(set)
    for c in cases:
        previous=original[c['case_id']];grouped[c['world_id']].add(c['role'])
        assert all(c[key]==previous[key] for key in ['case_id','world_id','question','answer_spec','role','family','template_group_id'])
    assert all(roles==ROLES for roles in grouped.values())
    oldrows=defaultdict(dict)
    for r in rows(OLD/'verified_remote/run/baseline/baseline.jsonl'):oldrows[r['world_id']][r['role']]=r
    assert all(oldrows[wid]['control']['valid'] and oldrows[wid]['control']['grade']['outcome']=='correct' and oldrows[wid]['trap']['valid'] and oldrows[wid]['trap']['grade']['outcome']=='lure' for wid in grouped)
    jobs={name:read(bundle/(name+'_job.json')) for name in ['qa','development']}
    for name,job in jobs.items():
        assert job['stage']==name and job['dataset_file']=='development_dataset.json' and job['dataset_sha256']==sha(bundle/'development_dataset.json')==plan['development_dataset_sha256']
        assert job['protocol_sha256']==sha(bundle/'baseline_plan.json') and job['code_sha256']==sha(code)
        assert job['source_root_protocol_sha256']==sha(STUDY/'root_protocol.json') and job['source_fresh_split_sha256']==sha(STUDY/'root_fresh_split.json')
        assert job['original_allocation_start_unix']==read(STUDY/'allocation_receipt.json')['conservative_allocation_start_unix']==read(bundle/'runtime_start.json')['unix']
        assert job['scope_primary_generations']==(4 if name=='qa' else 210)
    manifest_path=bundle/'execution_manifest.json';manifest=read(manifest_path)
    assert sha(manifest_path)==receipt['execution_manifest_sha256'] and all(job['execution_manifest_sha256']==sha(manifest_path) for job in jobs.values())
    for name,proof in manifest.items():assert sha(bundle/name)==proof['sha256'] and (bundle/name).stat().st_size==proof['bytes']
    archive=WORK/'initial_bundle.zip';assert sha(archive)==receipt['bundle_sha256']
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None;names=z.namelist()
        assert len(names)==len(set(names)) and all('locked' not in name.lower() and 'fresh_calibration_dataset' not in name for name in names)
        for name in names:
            assert not name.startswith(('/','\\')) and '..' not in Path(name).parts
            assert z.read(name)==(bundle/name).read_bytes()
    assert receipt['fresh_calibration_inputs_in_bundle']==receipt['fresh_final_inputs_in_bundle']==0 and receipt['data_inputs_in_bundle']==16
    tree=ast.parse(code.read_text(encoding='utf8'));pure=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in ['advance_gate','window_applies']]
    assert len(pure)==2;ns={};exec(compile(ast.Module(body=pure,type_ignores=[]),str(code),'exec'),ns)
    advance,applies=ns['advance_gate'],ns['window_applies']
    state='not_open';step=0;observed=[]
    for decoded in ['FINAL','FINAL:','FINAL: ','FINAL: 7','FINAL: 7a','FINAL: 7ab','FINAL: 7abc']:
        state,step=advance(state,step,decoded);observed.append((state,step,applies('content_first1',False,state,step),applies('content_first4',False,state,step)))
    assert [x[2] for x in observed]==[False,False,True,False,False,False,False] and [x[3] for x in observed]==[False,False,True,True,True,True,False]
    assert advance('not_open',0,'FINAL: 7')==('missed_boundary',0)
    assert advance('not_open',0,'Answer: 7')==('not_open',0)
    assert not any(applies(w,True,'open',1) for w in ['content_first1','content_first4','content_all'])
    synthetic=read(STUDY/'gate_synthetic_QA.json');assert synthetic['worker_sha256']==sha(code) and synthetic['all_checks_PASS'] is True
    resource=plan['resources'];assert resource['max_generations']==3000 and resource['max_TF_forwards']==12000 and resource['max_elapsed_seconds']==14400 and resource['max_owned_GPU']==1
    assert sum(resource['budget_terms'].values())==resource['worst_generation_count']==2374 and resource['planned_TF_forwards']==0
    result={'status':'PASS','audit_release':True,'stage':'actual_QA4_only','worker_sha256':sha(code),'protocol_sha256':sha(bundle/'baseline_plan.json'),
            'root_protocol_sha256':sha(STUDY/'root_protocol.json'),'execution_manifest_sha256':sha(manifest_path),'bundle_sha256':sha(archive),'qa_job_sha256':sha(bundle/'qa_job.json'),
            'development_inputs':16,'fresh_calibration_remote_inputs':0,'fresh_locked_remote_inputs':0,'previous_4feature_vector_exact':True,'fixed_vector_L2':vector_norm,
            'selected_feature_ids':FEATURES,'unmodified_old_questions_answer_specs':True,'original_case_TSP_rejoined':4,'policy_grid':12,'independent_prefix_forecast_boundary_PASS':True,
            'requested_model_generations':4,'teacher_forced_forwards':0,'development_generation_authorized':False,'calibration_or_final_authorized':False,
            'requirements':['Actual QA requires local model/software/template/identity/encoder receipt and first-edited BF16 before/after bit verification before ACK.',
                            'Reference2 uncapped and development192 require the next stage GO after actualQA PASS; no fresh inputs under this gate.',
                            'Old17 work-rate results are descriptive source only; new old-data generation is original4worlds, not an extra17world panel.']}
    save('initial_QA_launch_approval.json',result);return result

def development():
    import numpy as np
    v=STUDY/'verified_remote';run=v/'run';bundle=WORK/'bundle';permit=read(OUT/'development_launch_approval.json')
    cfg=run/'configs/development';job=read(cfg/'job.json');go=read(cfg/'GO.json')
    assert sha(cfg/'job.json')==permit['job_sha256'] and go['job_sha256']==permit['job_sha256'] and go['code_sha256']==permit['worker_sha256'] and go['root_release'] and go['audit_release']
    assert sha(cfg/'GO.json')==sha(STUDY/'root_development_GO.json') and go['audit_receipt_sha256']==sha(OUT/'development_launch_approval.json')
    data=read(bundle/'development_dataset.json');cases={c['case_id']:c for c in data['cases']};assert len(cases)==16
    plan=read(bundle/'baseline_plan.json');tok=read(run/'tokenizer_receipt.json')
    with np.load(run/'fixed_directions.npz') as f:directions={key:f[key] for key in f.files}
    path=run/'development/baseline.jsonl';base=rows(path);baseline={r['case_id']:r for r in base}
    assert len(base)==len(baseline)==16 and set(baseline)==set(cases)
    pairs=defaultdict(dict)
    for r in base:
        assert r['policy'] is None and r['control']=='SAE_fixed';verify_row(r,cases[r['case_id']],directions,tok)
        pairs[r['world_id']][r['role']]=r
    assert all(set(p)==ROLES for p in pairs.values())
    correct=lambda r:r['valid'] and r['grade']['outcome']=='correct'
    tsp={wid for wid,p in pairs.items() if correct(p['control']) and p['trap']['valid'] and p['trap']['grade']['outcome']=='lure'}
    refs_path=run/'development/legacy_uncapped_replications.jsonl';references=rows(refs_path) if refs_path.exists() else []
    assert len(references)==len({r['world_id'] for r in references}) and {r['world_id'] for r in references}<=set(plan['legacy_uncapped_replication_T_worlds'])
    old=rows(OLD/'verified_remote/run/sae_fit/work_rate_9b_k50_L31_prompt_end_continuation/causal_ranked_natural_actual_diagnostics.jsonl')
    old_refs={r['world_id']:r for r in old if r['feature_ids']==FEATURES}
    replication=[]
    for r in references:
        assert r['role']=='trap' and r['control']=='SAE_fixed'
        assert r['policy']==dict(plan['legacy_uncapped_configuration'],policy_id='legacy_uncapped')
        verify_row(r,cases[r['case_id']],directions,tok)
        replication.append({'world_id':r['world_id'],'actual_correct':correct(r),'IDs_equal_original_success':r['generated_ids']==old_refs[r['world_id']]['generated_ids']})
    policies={p['policy_id']:p for p in plan['policies']};metrics=[];policy_rows=0;counts=Counter();allrows=[]
    root=run/'development/policies'
    for folder in sorted(root.iterdir()) if root.exists() else []:
        assert folder.is_dir() and folder.name in policies
        p=policies[folder.name];rr=rows(folder/'results.jsonl');edited={r['case_id']:r for r in rr}
        assert len(rr)==len(edited)==16 and set(edited)==set(cases)
        for r in rr:
            assert r['policy']==p and r['control']=='SAE_fixed';outcome=verify_row(r,cases[r['case_id']],directions,tok)
            counts[p['policy_id']+'|'+r['role']+'|'+outcome]+=1
        losses={role:sum(correct(baseline[cid]) and not correct(r) for cid,r in edited.items() if r['role']==role) for role in ['control','counterfactual','paraphrase']}
        denominators={role:sum(correct(baseline[cid]) for cid,r in edited.items() if r['role']==role) for role in losses}
        corrected=sorted(r['world_id'] for r in rr if r['role']=='trap' and r['world_id'] in tsp and correct(r))
        allvalid=all(r['valid'] and r['eos_terminated'] for r in rr)
        metrics.append({'policy':p,'TSP_denominator':len(tsp),'corrected_TSP_worlds':corrected,'corrected_TSP_count':len(corrected),
                        'harm':losses,'baseline_correct_denominators':denominators,'all16_valid_EOS':allvalid,'valid_EOS':sum(r['valid'] for r in rr),
                        'eligible':bool(corrected and not any(losses.values()) and allvalid),
                        'edited_inputs':sum(bool(r['edited_steps']) for r in rr),'nonzero_edited_inputs':sum(any(e['actual_delta_norm']>0 for e in r['runtime_post_hook']) for r in rr)})
        policy_rows+=len(rr);allrows+=rr
    complete=(run/'development/complete.json').exists()
    if complete:
        assert len(metrics)==12 and policy_rows==192 and len(references)==2 and read(run/'development/complete.json')['expected_policy_responses']==192
        assert read(run/'development/complete.json')['ledger']=={'generations':214,'TF_forwards':0}
        assert 214<=read(run/'ledger.json')['generations']<=3000 and read(run/'ledger.json')['TF_forwards']==0
    order={key:i for i,key in enumerate(plan['selection']['window_order'])}
    eligible=sorted([m for m in metrics if m['eligible']],key=lambda m:(-m['corrected_TSP_count'],m['policy']['dose'],order[m['policy']['window']],m['policy']['policy_id']))[:2]
    events=[e for r in allrows for e in r['runtime_post_hook']]
    result={'status':'PASS_complete' if complete else 'PASS_recovered_partial','baseline_rows':16,'legacy_uncapped_rows':len(references),'legacy_uncapped_reference':replication,
            'policy_rows':policy_rows,'policies_checked':len(metrics),'native_TSP_worlds':sorted(tsp),'metrics':metrics,'outcomes':dict(counts),
            'mechanical_shortlist_policy_ids':[m['policy']['policy_id'] for m in eligible] if complete else None,
            'all_actual_BF16_norm_caps_and_causal_windows_checked':True,'maximum_recorded_actual_ratio':max([e['actual_ratio'] for e in events],default=0),
            'norm_cap_clipped_events':sum(e['requested_uncapped_ratio']>.1 for e in events),'rounding_backoff_events':sum(e['backoff_count']>0 for e in events),'zero_fallback_events':sum(e['fallback_zero'] for e in events),
            'fresh_calibration_or_final_release':False,'interpretation':'12 settings share4 old development TSP worlds; do not count48 setting-world attempts as48 independent situations. Uncapped reference is not an eligibility candidate.'}
    save('development_evidence_audit.json',result)
    return {key:value for key,value in result.items() if key not in ['outcomes','metrics']}

def calibration_launch():
    import zipfile
    v=STUDY/('transport/snapshots/0015_development_complete' if HISTORICAL else 'verified_remote');bundle=WORK/'bundle'
    evidence=read(OUT/'development_evidence_audit.json');assert evidence['status']=='PASS_complete' and evidence['policy_rows']==192
    assert read(v/'run/ledger.json')=={'generations':214,'TF_forwards':0}
    freeze_path=STUDY/'development_policy_freeze.json';freeze=read(freeze_path)
    assert sha(freeze_path)=='babc124b5f7c5fcb725f1897a2ed5715ed54c2de73efc7b757c40fc2e89eee41'
    assert freeze['selector_sha256']==sha(ROOT/'scripts/freeze_ct_or_clear_9b_small_policies_20261116.py')=='fb4e18b65765564bb0973d2a3e93b9eedb57313087999de8bc277426c7c2f8c3'
    assert freeze['protocol_sha256']==sha(bundle/'baseline_plan.json') and freeze['root_protocol_sha256']==sha(STUDY/'root_protocol.json')
    assert freeze['root_fresh_split_sha256']==sha(STUDY/'root_fresh_split.json') and freeze['fixed_four_vector_sha256']==sha(bundle/'fixed_four_vector.npz')
    expected=evidence['mechanical_shortlist_policy_ids'];assert expected==['d1_content_first1','d1_content_first4']
    assert freeze['eligible_train_policy_ids']==expected and freeze['main_identity_locked_from_development'] is False and freeze['diagnostic_can_be_promoted'] is False
    by={p['policy']['policy_id']:p for p in evidence['metrics']}
    assert len(freeze['metrics'])==12
    for item in freeze['metrics']:
        other=by[item['policy']['policy_id']]
        assert item['policy']==other['policy'] and item['corrected_TSP_worlds']==other['corrected_TSP_worlds'] and item['corrected_TSP_count']==other['corrected_TSP_count']
        assert item['eligible']==other['eligible'] and item['all_valid_EOS']==other['all16_valid_EOS']
        assert {role:len(values) for role,values in item['harm'].items()}==other['harm']
        assert item['TSP_worlds']==evidence['native_TSP_worlds']
    original=read(bundle/'baseline_plan.json')['policies'];policies={p['policy_id']:p for p in original}
    expected_policies=[dict(policies[pid],evaluation_roles=['candidate_main']) for pid in expected]
    assert freeze['policies']==expected_policies and freeze['predefined_diagnostic_policy']==policies['d1_original_all']
    for name,value in freeze['source_SHA256'].items():assert sha(repo_path(name))==value
    job_path=bundle/'calibration_job.json';job=read(job_path);receipt=read(STUDY/'calibration_job_freeze_receipt.json')
    assert sha(job_path)==receipt['job_sha256']=='31f846cb5cba3ca1f91a44c330f648daf544a1f716042e4a9ef3343a8ac413ff'
    assert job['stage']=='calibration' and job['policies']==freeze['policies'] and job['frozen_policy_sha256']==sha(freeze_path)
    assert job['protocol_sha256']==freeze['protocol_sha256'] and job['execution_manifest_sha256']=='c3195e8d865e85a0ccf4e94eb7b930da7f1a3d508e60351ff1fc985a69868c1f'
    assert job['code_sha256']=='4745fd8d2a2c0c3591077932a20285cb23f84b73c4ca53e18505d6f03dc39a32'
    assert job['dataset_sha256']=='671ae64c8638aa9f8f10f7d91e519389b472a642d2a2287490b108426eec9029'
    assert sha(bundle/job['dataset_file'])==job['dataset_sha256'] and sha(bundle/job['frozen_policy_file'])==sha(freeze_path)
    assert job['scope_primary_generations']==360 and job['expected_ledger_before']=={'generations':214,'TF_forwards':0} and job['expected_ledger_after']=={'generations':574,'TF_forwards':0}
    assert job['controls']==['SAE_fixed'] and job['original_allocation_start_unix']==read(STUDY/'allocation_receipt.json')['conservative_allocation_start_unix']
    archive=WORK/'calibration_bundle.zip';assert sha(archive)==receipt['bundle_sha256']=='4e847fb40843cc463ce7da3e55ddbea4e1f13b8fd57292e19f0005f218661fa6'
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and set(z.namelist())==set(receipt['bundle_files'])=={'calibration_dataset.json','development_policy_freeze.json','calibration_job.json'}
        assert all(z.read(name)==(bundle/name).read_bytes() for name in z.namelist())
    assert not any((v/'run/calibration').rglob('*.jsonl')) and not any((v/'run/final').rglob('*.jsonl'))
    result={'status':'PASS','audit_release':True,'stage':'fresh_calibration360_only','source_development_evidence_sha256':sha(OUT/'development_evidence_audit.json'),
            'development_policy_freeze_sha256':sha(freeze_path),'job_sha256':sha(job_path),'bundle_sha256':sha(archive),'worker_sha256':job['code_sha256'],
            'protocol_sha256':job['protocol_sha256'],'dataset_sha256':job['dataset_sha256'],'policies':expected_policies,'selection_equals_independent_all12_metrics':True,
            'all12_training_settings_valid_and_safe':True,'old_uncapped_reference2_correct_and_original_IDs_equal':True,
            'expected_start_ledger':job['expected_ledger_before'],'expected_end_ledger':job['expected_ledger_after'],'baseline_inputs':120,'intervention_inputs':240,
            'locked_final_release':False,'no_locked_input_in_calibration_bundle':True,'standing_authorization_sha256':sha(STUDY/'root_standing_scope_authorization.json')}
    save('calibration_launch_approval.json',result);return result

def final_launch():
    import zipfile
    bundle=WORK/'bundle';run=STUDY/('transport/snapshots/0031_calibration_complete/run' if HISTORICAL else 'verified_remote/run')
    evidence=read(OUT/'calibration_evidence_audit.json')
    assert evidence['status']=='PASS_complete' and evidence['baseline_rows']==120 and evidence['intervention_rows']==240
    assert read(run/'ledger.json')=={'generations':574,'TF_forwards':0}
    before=STUDY/'development_policy_freeze.json';freeze_path=STUDY/'frozen_final_policy.json';freeze=read(freeze_path)
    assert sha(freeze_path)=='df12ec49f3318735880a9d75472d01fc4ee3a26a2e0743e3c0bab8d9941189c4'
    assert freeze['selector_sha256']==sha(ROOT/'scripts/freeze_ct_or_clear_9b_small_policies_20261116.py')=='fb4e18b65765564bb0973d2a3e93b9eedb57313087999de8bc277426c7c2f8c3'
    assert freeze['protocol_sha256']==sha(bundle/'baseline_plan.json') and freeze['root_protocol_sha256']==sha(STUDY/'root_protocol.json')
    assert freeze['root_fresh_split_sha256']==sha(STUDY/'root_fresh_split.json') and freeze['fixed_four_vector_sha256']==sha(bundle/'fixed_four_vector.npz')
    assert freeze['development_freeze_sha256']==sha(before)
    metrics={m['policy_id']:m for m in evidence['metrics']};assert len(freeze['calibration_metrics'])==len(metrics)==2
    for item in freeze['calibration_metrics']:
        other=metrics[item['policy']['policy_id']]
        assert item['policy'] in read(before)['policies']
        assert item['corrected_TSP_worlds']==other['corrected_TSP_worlds'] and item['corrected_TSP_count']==other['corrected_TSP_count']
        assert item['TSP_worlds']==evidence['native_TSP_worlds'] and item['eligible']==other['eligible']
        assert item['all_valid_EOS']==other['all_valid_EOS'] and {k:len(v) for k,v in item['harm'].items()}==other['harm']
        assert item['actually_edited_inputs']==other['actually_edited_inputs'] and item['inputs']==other['rows']==120
    assert not any(m['eligible'] for m in metrics.values()) and freeze['main_policy']=={'kind':'identity'}
    diagnostic=dict(read(before)['predefined_diagnostic_policy'],evaluation_roles=['predefined_diagnostic_only'])
    assert freeze['policies']==[diagnostic] and diagnostic['policy_id']=='d1_original_all'
    assert freeze['no_final_retuning'] and freeze['policy_frozen_before_final_input_release'] and freeze['no_locked_response_read']
    for name,digest in freeze['calibration_source_SHA256'].items():assert sha(repo_path(name))==digest
    job_path=bundle/'final_job.json';job=read(job_path);receipt=read(STUDY/'final_job_freeze_receipt.json')
    assert sha(job_path)==receipt['job_sha256']=='98e6ee0dd8a56b44e671e5675ace05aea118f8db6280ad31117ed13bcba3408c'
    assert job['stage']=='final' and job['policies']==freeze['policies'] and job['frozen_policy_sha256']==sha(freeze_path)
    assert sha(bundle/job['frozen_policy_file'])==sha(freeze_path)
    assert job['protocol_sha256']==freeze['protocol_sha256'] and job['execution_manifest_sha256']=='c3195e8d865e85a0ccf4e94eb7b930da7f1a3d508e60351ff1fc985a69868c1f'
    assert job['code_sha256']==sha(bundle/'worker.py')=='4745fd8d2a2c0c3591077932a20285cb23f84b73c4ca53e18505d6f03dc39a32'
    assert job['source_root_protocol_sha256']==freeze['root_protocol_sha256'] and job['source_fresh_split_sha256']==freeze['root_fresh_split_sha256']
    assert job['dataset_sha256']==sha(STUDY/'locked_fresh_final_dataset.json')==sha(bundle/job['dataset_file'])=='2b1b44e20502f082ebbf735bf557603065bb8d02139c635fbd8a71f5aee21ac2'
    assert job['scope_primary_generations']==960 and job['expected_ledger_before']=={'generations':574,'TF_forwards':0} and job['expected_ledger_after']=={'generations':1534,'TF_forwards':0}
    assert job['controls']==freeze['final_controls']==read(bundle/'baseline_plan.json')['controls'] and len(job['controls'])==7
    assert job['policy_frozen_before_final_input_release'] and job['original_allocation_start_unix']==read(STUDY/'allocation_receipt.json')['conservative_allocation_start_unix']
    archive=WORK/'final_bundle.zip';assert sha(archive)==receipt['bundle_sha256']=='30446d7a23cb298a3b5400e4c650fc56a2506e49a51e72ab4df27e837747fc21'
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and set(z.namelist())==set(receipt['bundle_files'])=={'final_dataset.json','frozen_final_policy.json','final_job.json'}
        assert all(z.read(name)==(bundle/name).read_bytes() for name in z.namelist())
    assert not any((run/'final').rglob('*.jsonl'))
    result={'status':'PASS','audit_release':True,'stage':'locked_final960_only','source_calibration_evidence_sha256':sha(OUT/'calibration_evidence_audit.json'),
            'final_policy_freeze_sha256':sha(freeze_path),'job_sha256':sha(job_path),'bundle_sha256':sha(archive),'worker_sha256':job['code_sha256'],
            'dataset_sha256':job['dataset_sha256'],'main_policy':freeze['main_policy'],'policies':freeze['policies'],'controls':job['controls'],
            'selection_equals_independent_complete_calibration_metrics':True,'policy_frozen_before_any_final_response':True,
            'expected_start_ledger':job['expected_ledger_before'],'expected_end_ledger':job['expected_ledger_after'],
            'baseline_inputs':120,'intervention_inputs':840,'no_final_retuning':True,'standing_authorization_sha256':sha(STUDY/'root_standing_scope_authorization.json')}
    save('final_launch_approval.json',result);return result

def runtime_qa_reproduction():
    import numpy as np
    root=STUDY/'transport/snapshots/0000_qa_complete';run=root/'run'
    manifest=read(root/'checkpoint_manifest.json')
    checkpoint_file=lambda name:(root/name) if (root/name).exists() else STUDY/'verified_remote'/name
    for name,item in manifest.items():
        p=checkpoint_file(name);assert p.stat().st_size==item['bytes'] and sha(p)==item['sha256']
    assert len(manifest)==14
    tok=read(run/'tokenizer_receipt.json');receipt=read(run/'SAE_receipt.json')
    assert tok['canonical_prefix_token_ids']==[95429,25,220] and tok['stop_token_ids']==[248044,248046]
    assert not tok['forced_prefix'] and not tok['enable_thinking'] and tok['greedy']
    assert receipt['checkpoint']['sha256']=='c0a76e3b4be583344525acbef6306784b26ecd085d73cc3349d86f7e0a3650a4'
    assert receipt['checkpoint']['revision']=='7bb2370d360e566b2d8acb8b3d15a0b2b88f52a8' and receipt['checkpoint']['layer']==31
    assert receipt['four_feature_ids']==FEATURES and receipt['new_fitting'] is False
    with np.load(checkpoint_file('run/fixed_directions.npz')) as f:directions={name:f[name] for name in f.files}
    assert sha(checkpoint_file('run/fixed_directions.npz'))==receipt['fixed_directions_sha256']=='fefc3364aa9d5898aa1f6021ae2705c573f046da7d82c68afdc5389c7498e61e'
    with np.load(WORK/'bundle/fixed_four_vector.npz') as f:assert np.array_equal(f['prompt_end'],directions['SAE_fixed'])
    assert np.array_equal(directions['reverse_SAE'],-directions['SAE_fixed']) and np.count_nonzero(directions['zero_identity'])==0
    assert all(a.shape==(4096,) and a.dtype==np.float32 and np.isfinite(a).all() for a in directions.values())
    assert all(np.isclose(np.linalg.norm(a),np.linalg.norm(directions['SAE_fixed']),rtol=3e-7) for k,a in directions.items() if k!='zero_identity')
    pool=np.array([i for i in range(65536) if i not in FEATURES])
    for name,item in receipt['random_controls'].items():
        assert np.random.default_rng(item['seed']).choice(pool,4,replace=False).tolist()==item['feature_ids']
        assert item['assigned_signed_coefficients']==[5.256330966949463,-1.7503557205200195,4.60530948638916,8.776212692260742]
    cases={c['case_id']:c for c in read(WORK/'bundle/development_dataset.json')['cases']}
    qa=rows(run/'qa/results.jsonl');assert len(qa)==4
    by={r['qa']:r for r in qa};assert set(by)=={'unmodified','zero_original','zero_content_first1','nonzero_capped_first1'}
    native=by['unmodified'];bits_checks=[]
    for r in qa:
        verify_row(r,cases[r['case_id']],directions,tok)
        assert r['generated_ids']==native['generated_ids']==[95429,25,220,22,248046]
        if r['policy'] is None:continue
        event=r['runtime_post_hook'][0];p=checkpoint_file(event['state_file']);assert sha(p)==event['state_sha256']
        with np.load(p) as f:
            bits=f['states'];assert bits.shape==(2,4096) and bits.dtype==np.uint16
            before,after=(bits.astype(np.uint32)<<16).view(np.float32)
        intended=before+directions[r['control']]*np.float32(event['scale_after_cap_rounding'])
        raw=intended.view(np.uint32)
        expected=((raw+np.uint32(0x7fff)+((raw>>16)&1))>>16).astype(np.uint16)
        assert np.array_equal(expected,bits[1])
        hn=float(np.linalg.norm(before));dn=float(np.linalg.norm(after-before));ratio=dn/hn
        assert np.isclose(hn,event['before_norm'],rtol=3e-7) and np.isclose(dn,event['actual_delta_norm'],rtol=3e-7) and ratio<=.1+1e-8
        assert np.isclose(ratio,event['actual_ratio'],rtol=3e-7)
        if r['qa']=='zero_original':assert np.array_equal(bits[0],bits[1]) and event['predicted_generated_index']==0
        else:assert event['predicted_generated_index']==3 and event['observed_generated_prefix_ids']==tok['canonical_prefix_token_ids'] and event['body_step']==1
        bits_checks.append({'qa':r['qa'],'BF16_RNE_bits_exact':True,'actual_ratio':ratio,'selected_change_L1_reported':event['selected_change_L1'],'nonselected_change_L1_reported':event['nonselected_change_L1']})
    prompts=read(run/'qa/prompts.json');oldprompts=read(OLD/'verified_remote/run/baseline/prompts.json')
    for cid,p in prompts.items():assert p['input_ids']==oldprompts[cid]['input_ids'] and p['text']==oldprompts[cid]['text']
    assert read(run/'ledger.json')=={'generations':4,'TF_forwards':0}
    result={'status':'PASS','issued_QA_receipt_sha256':sha(OUT/'runtime_QA_independent_audit.json'),'checkpoint_payload_files':len(manifest),
            'QA4_full_answer_and_actual_window_checks':True,'BF16_before_after_checks':bits_checks,'zero_generated_IDs_equal_native':True,
            'actual_encoder_reencoding_independent_recompute':False,'encoder_diagnostic_limitation':'Selected/nonselected latent changes are preserved runtime observations; offline replay recomputes BF16 edits, not the full2GB SAE encoder.',
            'directions_persisted_and_random_IDs_reproduced':True,'original_prompt_tokenIDs_and_text_match':True}
    save('runtime_QA_reproduction_audit.json',result);return result

def panel(stage):
    import numpy as np
    assert stage in ['calibration','final']
    v=STUDY/'verified_remote';run=v/'run';cfg=run/'configs'/stage
    job=read(cfg/'job.json');go=read(cfg/'GO.json');plan=read(WORK/'bundle/baseline_plan.json')
    assert job['stage']==stage and go['root_release'] and go['audit_release'] and go['job_sha256']==sha(cfg/'job.json')
    assert sha(cfg/'job.json')==sha(WORK/'bundle'/(stage+'_job.json')) and sha(cfg/'GO.json')==sha(STUDY/('root_'+stage+'_GO.json'))
    assert go['audit_receipt_sha256']==sha(OUT/(stage+'_launch_approval.json'))
    assert job['code_sha256']==go['code_sha256']=='4745fd8d2a2c0c3591077932a20285cb23f84b73c4ca53e18505d6f03dc39a32'
    assert job['protocol_sha256']==sha(WORK/'bundle/baseline_plan.json')=='b9c27489d22d9403581c052d344d8cc7c0f140468d4ae0000703198a8c3a7b3c'
    source=STUDY/('fresh_calibration_dataset.json' if stage=='calibration' else 'locked_fresh_final_dataset.json')
    assert sha(source)==job['dataset_sha256'];data=read(source);cases={c['case_id']:c for c in data['cases']}
    assert len(cases)==len(data['cases'])==120 and len({c['world_id'] for c in cases.values()})==30
    freeze_path=STUDY/('development_policy_freeze.json' if stage=='calibration' else 'frozen_final_policy.json')
    assert sha(freeze_path)==job['frozen_policy_sha256'] and read(freeze_path)['policies']==job['policies']
    policies={p['policy_id']:p for p in job['policies']};assert len(policies)==len(job['policies']) and 1<=len(policies)<=2
    tok=read(run/'tokenizer_receipt.json');assert sha(run/'tokenizer_receipt.json')==sha(STUDY/'transport/snapshots/0000_qa_complete/run/tokenizer_receipt.json')
    assert sha(STUDY/'verified_remote/model_receipt_9b.json')==sha(STUDY/'transport/snapshots/0000_qa_complete/model_receipt_9b.json')
    assert sha(run/'SAE_receipt.json')==sha(STUDY/'transport/snapshots/0000_qa_complete/run/SAE_receipt.json')
    assert sha(run/'fixed_directions.npz')=='fefc3364aa9d5898aa1f6021ae2705c573f046da7d82c68afdc5389c7498e61e'
    with np.load(run/'fixed_directions.npz') as f:directions={name:f[name] for name in f.files}
    base=rows(run/stage/'baseline.jsonl');baseline={r['case_id']:r for r in base}
    assert len(base)==len(baseline)==120 and set(baseline)==set(cases)
    prompts=read(run/stage/'prompts.json');assert set(prompts)==set(cases)
    qa=read(STUDY/'transport/snapshots/0000_qa_complete/run/qa/prompts.json')
    oldcases={c['case_id']:c for c in read(WORK/'bundle/development_dataset.json')['cases']}
    qid=next(iter(qa));prefix,suffix=qa[qid]['text'].split(oldcases[qid]['question'])
    for cid,prompt in prompts.items():
        assert prompt['text']==prefix+cases[cid]['question']+suffix
        assert prompt['input_ids'][-4:]==[248068,271,248069,271]
    save(stage+'_actual_prompt_audit.json',{'status':'PASS','inputs':120,'source_dataset_sha256':sha(source),
         'actual_prompts_sha256':sha(run/stage/'prompts.json'),'all120_prompt_texts_equal_fixed_template_plus_exact_source_question':True,
         'all120_input_IDs_end_in_closed_thinking_template':True,'forced_prefix':False})
    pairs=defaultdict(dict)
    for r in base:
        assert r['policy'] is None and r['control']=='SAE_fixed';verify_row(r,cases[r['case_id']],directions,tok)
        pairs[r['world_id']][r['role']]=r
    assert all(set(pair)==ROLES for pair in pairs.values())
    correct=lambda r:r['valid'] and r['grade']['outcome']=='correct'
    tsp={wid for wid,p in pairs.items() if correct(p['control']) and p['trap']['valid'] and p['trap']['grade']['outcome']=='lure'}
    controls=plan['controls'] if stage=='final' else ['SAE_fixed'];metrics=[];total=0;events=[];latent_diagnostics=[];quality=[]
    seenfolders={p.name for p in (run/stage/'policies').iterdir() if p.is_dir()} if (run/stage/'policies').exists() else set()
    assert seenfolders<=set(policies)
    strata={w['world_id']:{'N':w['oracle']['workers'],'gold':w['answer_spec']['gold'],'context':w['context_family_id']} for w in data['worlds']}
    for pid in sorted(seenfolders):
        p=policies[pid];folders={d.name for d in (run/stage/'policies'/pid).iterdir() if d.is_dir()};assert folders<=set(controls)
        for label in sorted(folders):
            path=run/stage/'policies'/pid/label/'results.jsonl';rr=rows(path);edited={r['case_id']:r for r in rr}
            assert len(rr)==len(edited) and set(edited)<=set(cases)
            quality.append({'policy_id':pid,'control':label,'source_sha256':sha(path),**response_quality(rr)})
            for r in rr:
                assert r['policy']==p and r['control']==label and r['frozen_policy_sha256']==job['frozen_policy_sha256']
                verify_row(r,cases[r['case_id']],directions,tok)
                if label=='zero_identity' or r['edited_steps']==0:
                    assert r['generated_ids']==baseline[r['case_id']]['generated_ids'] and r['response']==baseline[r['case_id']]['response']
            byworld=defaultdict(dict)
            for r in rr:byworld[r['world_id']][r['role']]=r
            corrected=sorted(r['world_id'] for r in rr if r['role']=='trap' and r['world_id'] in tsp and correct(r))
            losses={role:sum(correct(baseline[cid]) and not correct(r) for cid,r in edited.items() if r['role']==role) for role in sorted(ROLES)}
            denom={role:sum(correct(baseline[cid]) for cid,r in edited.items() if r['role']==role) for role in sorted(ROLES)}
            accuracy={role:sum(correct(r) for r in rr if r['role']==role) for role in sorted(ROLES)}
            totalrole={role:sum(r['role']==role for r in rr) for role in sorted(ROLES)}
            allvalid=len(rr)==120 and all(r['valid'] and r['eos_terminated'] for r in rr)
            consistent=[wid for wid in corrected if all(role in byworld[wid] and correct(byworld[wid][role]) for role in ['control','trap','counterfactual'])]
            stratum=[]
            for key in ['N','gold','context']:
                for value in sorted({str(x[key]) for x in strata.values()}):
                    cohort={wid for wid,s in strata.items() if str(s[key])==value}
                    stratum.append({'by':key,'value':value,'worlds':len(cohort),'native_TSP':len(tsp&cohort),'corrected_TSP':len(set(corrected)&cohort)})
            metrics.append({'policy_id':pid,'evaluation_roles':p.get('evaluation_roles',[]),'control':label,'rows':len(rr),
                            'native_TSP_denominator':len(tsp),'corrected_TSP_worlds':corrected,'corrected_TSP_count':len(corrected),
                            'correction_rate':len(corrected)/len(tsp) if tsp else None,'corrected_TSP_with_edited_C_and_CF_gold':consistent,
                            'harm':losses,'baseline_correct_denominators':denom,'accuracy_after':accuracy,'role_denominators':totalrole,'all_valid_EOS':allvalid,
                            'eligible':bool(label=='SAE_fixed' and corrected and not any(losses.values()) and allvalid),
                            'all_trap_after_correct':accuracy['trap'],'all_trap_native_correct':sum(correct(r) for r in base if r['role']=='trap'),
                            'actually_edited_inputs':sum(bool(r['edited_steps']) for r in rr),'strata_descriptive_only':stratum})
            observed=[e for r in rr for e in r['runtime_post_hook'] if e['latent_reencoded']]
            latent_diagnostics.append({'policy_id':pid,'control':label,'reencoded_edited_events':len(observed),
                'monitored_feature_ids':observed[0]['monitor_feature_ids'] if observed else [],
                'events_with_zero_selected_change':sum(e['selected_change_L1']==0 for e in observed),
                'events_with_zero_selected_change_and_nonzero_spillover':sum(e['selected_change_L1']==0 and e['nonselected_change_L1']>0 for e in observed),
                'selected_change_L1_sum':sum(e['selected_change_L1'] for e in observed),
                'nonselected_change_L1_sum':sum(e['nonselected_change_L1'] for e in observed),
                'support_changed_sum':sum(e['support_changed'] for e in observed),
                'interpretation':'Runtime reported sparse reencoding, first4 TOTAL edited events per input. Random conditions monitor their own sampled4 IDs; raw condition monitors an empty ID set so selected change is0 by construction. Selected-L1 values across these conditions refer to different ID sets. Not feature clamping or semantic repair evidence.'})
            total+=len(rr);events.extend(e for r in rr for e in r['runtime_post_hook'])
    complete=(run/stage/'complete.json').exists()
    if complete:
        info=read(run/stage/'complete.json');assert info['policy_count']==len(policies) and info['controls']==controls and info['no_policy_refitting'] is True and info['frozen_policy_sha256']==job['frozen_policy_sha256']
        assert total==120*len(policies)*len(controls) and len(metrics)==len(policies)*len(controls) and all(m['rows']==120 for m in metrics)
        expected=214+120+120*len(policies) if stage=='calibration' else job['expected_ledger_after']['generations']
        assert info['ledger']=={'generations':expected,'TF_forwards':0}
        assert expected<=read(run/'ledger.json')['generations']<=3000 and read(run/'ledger.json')['TF_forwards']==0
    result={'status':'PASS_complete' if complete else 'PASS_recovered_partial','stage':stage,'dataset_sha256':sha(source),'policy_freeze_sha256':sha(freeze_path),
            'baseline_rows':120,'intervention_rows':total,'policies':list(policies),'controls':controls,'native_TSP_worlds':sorted(tsp),
            'baseline_accuracy':{role:sum(correct(r) for r in base if r['role']==role) for role in sorted(ROLES)},'metrics':metrics,
            'whole_answer_grade_and_normalEOS_checked':True,'all_actual_hooks_and10percent_caps_checked':True,'zero_identity_IDs_equal_native':True,
            'maximum_recorded_actual_ratio':max([e['actual_ratio'] for e in events],default=0),'norm_cap_clipped_events':sum(e['requested_uncapped_ratio']>.1 for e in events),
            'rounding_backoff_events':sum(e['backoff_count']>0 for e in events),'zero_fallback_events':sum(e['fallback_zero'] for e in events),
            'interpretation':'TSP denominator uses native C-correct/T-designated-lure. Same-N C/T/CF triple-gold and N/gold/context strata are descriptive only, not additional selection criteria. Missing gates and all rows remain in denominators.'}
    save(stage+('_evidence_audit.json' if complete else '_recovered_partial_audit.json'),result)
    save(stage+'_latent_delivery_diagnostic.json',{'status':'PASS_complete' if complete else 'PASS_recovered_partial','stage':stage,'conditions':latent_diagnostics})
    save(stage+'_response_quality_audit.json',{'status':'PASS_complete' if complete else 'PASS_recovered_partial','stage':stage,
         'baseline':{'source_sha256':sha(run/stage/'baseline.jsonl'),**response_quality(base)},'conditions':quality,
         'actual_model_receipt_sha256':sha(STUDY/'verified_remote/model_receipt_9b.json'),'actual_SAE_receipt_sha256':sha(run/'SAE_receipt.json'),
         'actual_directions_sha256':sha(run/'fixed_directions.npz')})
    return {key:value for key,value in result.items() if key!='metrics'}

def resources():
    from datetime import datetime
    run=STUDY/'verified_remote/run';transport=STUDY/'transport'
    assert read(OUT/'final_evidence_audit.json')['status']=='PASS_complete'
    expected={run/'qa/results.jsonl':4,run/'development/baseline.jsonl':16,
              run/'development/legacy_uncapped_replications.jsonl':2,run/'calibration/baseline.jsonl':120,run/'final/baseline.jsonl':120}
    for p in read(WORK/'bundle/baseline_plan.json')['policies']:expected[run/'development/policies'/p['policy_id']/'results.jsonl']=16
    for stage in ['calibration','final']:
        job=read(run/'configs'/stage/'job.json')
        for p in job['policies']:
            for control in job['controls']:expected[run/stage/'policies'/p['policy_id']/control/'results.jsonl']=120
    assert set(run.rglob('*.jsonl'))==set(expected)
    counts={str(path.relative_to(ROOT)):len(rows(path)) for path in expected}
    assert all(counts[str(p.relative_to(ROOT))]==n for p,n in expected.items()) and sum(counts.values())==1534
    assert read(run/'ledger.json')=={'generations':1534,'TF_forwards':0}
    indexpath=transport/'final_stream_index.json';index=read(indexpath);assert len(index['batches'])==73
    ack_times=[];payload_total=0;chronology=[]
    for number,item in enumerate(index['batches']):
        batch=item['batch_id'];assert batch.startswith(f'{number:04d}_')
        ack=read(transport/(batch+'.ack.json'));snap=transport/'snapshots'/batch;manifest=read(snap/'checkpoint_manifest.json')
        assert ack['locally_verified'] and ack['batch_id']==batch and ack['archive_sha256']==item['archive_sha256']
        encoded=json.dumps(manifest,sort_keys=True).encode()
        assert hashlib.sha256(encoded).hexdigest()==item['manifest_sha256']
        for name,proof in manifest.items():
            p=snap/name if (snap/name).exists() else STUDY/'verified_remote'/name
            assert p.stat().st_size==proof['bytes'] and sha(p)==proof['sha256']
        payload_total+=len(manifest);ack_times.append(ack['utc_unix'])
        chronology.append({'batch_id':batch,'archive_sha256':item['archive_sha256'],'manifest_sha256':item['manifest_sha256'],'local_ACK_unix':ack['utc_unix']})
    assert ack_times==sorted(ack_times) and index['batches'][-1]['batch_id'].endswith('_final_complete')
    start=read(STUDY/'allocation_receipt.json')['conservative_allocation_start_unix']
    assert read(STUDY/'verified_remote/runtime_start.json')['unix']==start
    cleanup=read(STUDY/'owned_runtime_cleanup.json')
    assert cleanup['original_allocation_start_unix']==start and cleanup['owned_session_alias']=='ctor-9b-small1116'
    assert cleanup['owned_assignment_release_verified'] and not cleanup['after_owned_assignment_active'] and cleanup['under_original_4h_cap']
    assert cleanup['final_ledger']==read(run/'ledger.json')
    assert cleanup['stop_not_issued'] and cleanup['operator_stop_issued'] is False
    assert cleanup['termination_actor']==cleanup['termination_cause']=='unknown'
    probes=[read(STUDY/f'owned_assignment_absence_probe_{i}.json') for i in [1,2]]
    for name,item in cleanup['evidence'].items():assert sha(repo_path(name))==item['sha256'] and repo_path(name).stat().st_size==item['bytes']
    assert cleanup['no_other_session_touched'] and cleanup['new_runtime_created_for_cleanup'] is False
    for probe in probes:
        assert probe['authenticated_assignment_read'] is True and probe['active_assignments']==0
        assert probe.get('owned_assignment_active',probe.get('cached_endpoint_still_active')) is False
    probe_times=[probe.get('unix',datetime.fromisoformat(probe['UTC']).timestamp()) for probe in probes]
    assert start<ack_times[-1]<=probe_times[0]<=probe_times[1]==cleanup['allocation_absence_confirmed_unix']
    elapsed=probe_times[-1]-start
    assert elapsed<14400 and math.isclose(elapsed,cleanup['elapsed_until_release_check_seconds'],abs_tol=1e-6)
    if SKIP_UPSTREAM_PROTECTED:
        save('upstream_protected_check_skipped.json',{'status':'NOT_REEXECUTED','reason':'Standalone new-study replay omits older ZIP payloads. Original full protected-file check is preserved separately.'})
    else:
        protected=immutable();save('protected_artifacts_audit.json',protected)
    result={'status':'PASS','all_physical_generations_accounted_for':True,'response_files':len(counts),'response_file_counts':counts,
            'physical_ledger':read(run/'ledger.json'),'all73_snapshot_payload_SHA256_recomputed':True,'checkpoint_payload_occurrences':payload_total,
            'CRC_and_archive_SHA_at_collection':'Recorded locally verified ACKs; direct replay recomputes all persisted payload SHAs and canonical manifest binding.',
            'final_stream_index_sha256':sha(indexpath),'last_complete_checkpoint':index['batches'][-1]['batch_id'],
            'final_ACK_before_authenticated_owned_assignment_absence':True,'original_allocation_start_unix':start,'elapsed_until_owned_absence_check_seconds':elapsed,
            'under_original4h_cap':True,'owned_assignment_release_verified':True,'other_sessions_touched':False,
            'operator_stop_issued':False,'termination_actor':'unknown','termination_cause':'unknown',
            'owned_cleanup_receipt_sha256':sha(STUDY/'owned_runtime_cleanup.json'),'protected_original_artifacts_unchanged':None if SKIP_UPSTREAM_PROTECTED else True,
            'upstream_protected_check_reexecuted':not SKIP_UPSTREAM_PROTECTED,
            'chronology':chronology,'interpretation':'An ACK timestamp bounds a checkpoint from above; a checkpoint status timestamp may describe the preceding batch and is not used as the final completion upper bound.'}
    save('final_resource_and_transport_audit.json',result)
    return {k:v for k,v in result.items() if k not in ['response_file_counts','chronology']}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['immutable','fresh','initial-code','runtime-qa','development','calibration-launch','calibration','final-launch','final','resources'])
    p.add_argument('--output-dir',help='Optional separate local replay output; source receipts stay unchanged.')
    p.add_argument('--historical',action='store_true',help='Readonly launch-proof replay against pre-next-phase snapshots; never releases a new run.')
    p.add_argument('--skip-upstream-protected',action='store_true',help='Resources-only standalone replay; do not claim to rehash omitted prior ZIPs.');a=p.parse_args()
    if a.skip_upstream_protected:
        assert a.action=='resources';SKIP_UPSTREAM_PROTECTED=True
    if a.output_dir:
        REPLAY_OUT=(ROOT/a.output_dir).resolve();assert REPLAY_OUT.is_relative_to(ROOT)
    if a.historical:
        assert a.output_dir and a.action in ['initial-code','calibration-launch','final-launch'];HISTORICAL=True
    result={'immutable':immutable,'fresh':fresh,'initial-code':initial_code,'runtime-qa':runtime_qa_reproduction,'development':development,'calibration-launch':calibration_launch,'calibration':lambda:panel('calibration'),'final-launch':final_launch,'final':lambda:panel('final'),'resources':resources}[a.action]();print(json.dumps(result,ensure_ascii=True))
