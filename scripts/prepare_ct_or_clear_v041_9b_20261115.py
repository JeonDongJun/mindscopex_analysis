"""Freeze the current 161-world 9B-only native experiment before any response."""
from pathlib import Path
import collections,copy,hashlib,json,shutil,zipfile

R=Path(__file__).resolve().parents[1]
W=R/'_workspace/ct_or_clear_v041_9b_causal_20261115'
O=R/'results/ct_or_clear_v041_9b_causal_20261115'
B=W/'bundle'
DATA=R/'experiments/assets/ct_or_clear_v041_20261115/dataset.json'
SOURCE=R/'experiments/assets/ct_or_clear_v03_20261115/dataset.json'
DATA_SHA='67a7d9fd52cb5658036cf29228d8cff1d46dfcae41057a95f191691ea82201b2'
SEED='ct_or_v041_9b_20261115'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def unique_find(text,needle):
    assert text.count(needle)==1,(needle,text)
    i=text.index(needle);return {'start':i,'end':i+len(needle)}

def anchors(question,query,facts,roles,spans=None,cue=None):
    qspan=unique_find(question,query)
    sem=query.find('?')
    assert sem>=0,query
    chars={'query_end':qspan['start']+sem+1,'query_full_end':qspan['end']}
    proof=[]
    for index,fact in enumerate(facts):
        if spans is None:span=unique_find(question,fact);fragments=[span]
        else:
            found=[p for p in spans if p['source_fact_index']==index];assert len(found)==1
            p=found[0];fragments=p.get('fragments') or [{'start':p['start'],'end':p['end']}]
            assert all(0<=f['start']<f['end']<=len(question) for f in fragments)
        end=max(f['end'] for f in fragments)
        chars[f'fact_{index}_end']=end
        proof.append({'source_fact_index':index,'fact_role':roles[index],
                      'fragments':fragments,'last_fragment_end':end})
    if cue is not None:chars['cue_fact_end']=chars[f'fact_{cue}_end']
    return {'character_ends':chars,'fact_proof':proof,'query_span':qspan,
            'query_end_definition':'End of first task question through question mark; output-format sentences excluded.',
            'query_full_end_definition':'Entire byte-identical source query including answer-format instruction.',
            'token_alignment':'Token overlapping last character of the named semantic span; actual offsets and aliases saved, not equal token indices across C/T.'}

def main():
    assert sha(DATA)==DATA_SHA
    W.mkdir(parents=True,exist_ok=True);O.mkdir(parents=True,exist_ok=True);B.mkdir(exist_ok=True)
    previous=None
    if (O/'baseline_plan.json').exists():
        assert not list(O.rglob('baseline.jsonl')),'Cannot amend after any baseline response'
        assert read(O/'preparation_receipt.json')['responses_generated']==0
        previous=sha(O/'baseline_plan.json')
        archive=O/'baseline_plan_draft_pre_release_amendment.json'
        if not archive.exists():shutil.copy2(O/'baseline_plan.json',archive)
    data=read(DATA);source=read(SOURCE)
    assert len(data['worlds'])==161 and len(data['cases'])==322
    worlds={w['world_id']:w for w in data['worlds']}
    split_path=O/'root_frozen_split.json';protocol_path=O/'root_protocol.json'
    assert sha(split_path)=='355d47b74a1cfb7f593a469260c300ddf62897e517eed8feeb59ec708fe0ca6b'
    assert sha(protocol_path)=='24fb36d667febceedb07fb5b64f0270c6c832b9c8af36c2bd24f7bbf2e20e388'
    frozen=read(split_path);root_protocol=read(protocol_path)
    assert frozen['source_sha256']==DATA_SHA
    world_splits={w['world_id']:w['partition'] for w in frozen['worlds']}
    assert set(world_splits)==set(worlds)
    for item in frozen['worlds']:
        assert item['family']==worlds[item['world_id']]['family']
        assert item['template_group_id']==worlds[item['world_id']]['source_world']['template_group_id']
    context_splits=frozen['group_splits'];group_splits={g:s for fam,mapping in context_splits.items() for s,groups in mapping.items() for g in groups}
    source_diagnostics=[c for c in source['cases'] if c['role'] in ('counterfactual','paraphrase')]
    assert all(c['variant'] is None for c in source_diagnostics)
    original={(c['world_id'],c['role']):c for c in source_diagnostics}
    assert len(original)==len(source_diagnostics)==1440,'Each source CF/P must be unique; no silent variant overwrite'
    cases=[]
    for c in data['cases']:
        c=copy.deepcopy(c);w=worlds[c['world_id']];sw=w['source_world'];c.update(variant=0,analysis_split=world_splits[c['world_id']],template_group_id=sw['template_group_id'],context_family_id=sw['context_family_id'])
        paired=w[c['role']];assert c['question']==paired['question'] and c['answer_spec']==paired['answer_spec']
        c['semantic_anchors']=anchors(c['question'],sw['query'],sw['facts'],sw['fact_roles'],paired.get('fact_spans') if c['role']=='trap' else None,sw['cue_fact_index'])
        cases.append(c)
    for wid,w in worlds.items():
        sw=w['source_world']
        for role in ('counterfactual','paraphrase'):
            c=copy.deepcopy(original[(wid,role)]);c['source_case_id']=c['case_id'];c['source_variant']=c['variant'];c['case_id']=wid+'__v041_original_'+role
            c.update(variant=0,partition='positivity_selected_development',analysis_split=world_splits[wid],diagnostic_scope='Unique original source CF/P (source_variant=None); native variant0 denotes one diagnostic run, not a source C/T wording variant. Original-source comprehension diagnostic, not revised-trap syntax control')
            facts=sw['cf_facts'] if role=='counterfactual' else sw['facts'];query=sw['cf_query'] if role=='counterfactual' else sw['query']
            c['semantic_anchors']=anchors(c['question'],query,facts,sw['fact_roles'],None,sw['cue_fact_index'])
            cases.append(c)
    assert len(cases)==644 and len({c['case_id'] for c in cases})==644
    by_split={s:dict(collections.Counter(c['family'] for c in cases if c['role']=='control' and c['analysis_split']==s)) for s in ('train','validation','evaluation')}
    operators={w['world_id']:w['operator'] for w in frozen['worlds']}
    operator_distribution={s:dict(collections.Counter(operators[c['world_id']] for c in cases if c['role']=='trap' and c['analysis_split']==s)) for s in ('train','validation','evaluation')}
    dev_cases=[c for c in cases if c['analysis_split']!='evaluation'];eval_cases=[c for c in cases if c['analysis_split']=='evaluation']
    assert len(dev_cases)==560 and len(eval_cases)==84
    bundle_data={'name':'CT-OR Clear v0.4.1 frozen 9B development inputs','source_sha256':DATA_SHA,'source_version':'0.4.1-dev','worlds':[copy.deepcopy(w['source_world']) for wid,w in worlds.items() if world_splits[wid]!='evaluation'],'cases':dev_cases}
    dump(B/'dataset.json',bundle_data)
    dump(O/'locked_evaluation_dataset.json',{'name':'Locked evaluation: release only after frozen policy/root+audit GO','source_sha256':DATA_SHA,'worlds':[copy.deepcopy(w['source_world']) for wid,w in worlds.items() if world_splits[wid]=='evaluation'],'cases':eval_cases})
    shutil.copy2(split_path,B/'root_frozen_split.json');shutil.copy2(protocol_path,B/'root_protocol.json')
    old=read(R/'results/ct_or_clear_v03_qwen_sae_20261115/strict/baseline_plan.json')
    base_source=R/'experiments/jobs/ct_or_clear_v03_qwen_native_20261115.py'
    code=base_source.read_text(encoding='utf-8');assert code.count('total_memory>70*1024**3')==1
    code=code.replace('total_memory>70*1024**3','total_memory>20*1024**3')
    (B/'worker_base.py').write_text(code,encoding='utf-8')
    encoder=R/'results/ct_or_observed_sae_20261108/recovered/official_encoder.py';shutil.copy2(encoder,B/'official_encoder.py')
    catalog=read(R/'results/ct_or_observed_sae_20261108/catalog.json');checkpoints={}
    for repo in catalog['repositories']:
        if repo['model_key']!='9b':continue
        for cp in repo['entries']:
            ident=f'9b_k{repo["top_k"]}_L{cp["layer"]:02d}'
            checkpoints[ident]={**cp,**{k:repo[k] for k in ['repo_id','revision','top_k','d_model','d_sae','sae_training_target_repo','analyzed_model_repo','target_repo_matches','training_weight_revision_published']},'checkpoint_id':ident}
    dump(B/'SAE_catalog.json',{'checkpoints':checkpoints,'source_catalog_sha256':sha(R/'results/ct_or_observed_sae_20261108/catalog.json'),'mismatch_warning':'All pinned 9B SAEs were trained on Qwen3.5-9B-Base; current model is Qwen3.5-9B. Transfer validity and behavior preservation are measured, not assumed.'})
    plan={'study':'CT-OR Clear v0.4.1 9B-only native causal and SAE experiment','date':'2026-11-15','models':{'9b':old['models']['9b']},'model_order':['9b'],
          'source_dataset_sha256':DATA_SHA,'dataset_sha256':sha(B/'dataset.json'),'system':old['system'],'max_new_tokens':64,'truncation_extension_tokens':1024,
          'thinking':False,'sampling':False,'dtype':'bfloat16','CPU_offload':False,'TF32':False,'split_seed':SEED,'world_splits':world_splits,'group_splits':group_splits,'context_splits':context_splits,
          'world_counts_by_split_family':by_split,'operator_distribution_by_split':operator_distribution,
          'split_scope':'Predesignated context-group development transfer evaluation; all source worlds previously exposed, not a fresh-world holdout. Evaluation group cannot fit/select policy.',
          'baseline_scope':'Phase1 only train105+validation35 worlds,560 C/T/CF/P primary responses. Locked21 worlds84 responses physically absent from remote dev bundle. Eventual total644 after policy freeze and separately authorized evaluation release.',
          'baseline_phase1_partitions':['train','validation'],'baseline_phase1_cases':560,'eventual_baseline_cases':644,
          'root_split_sha256':sha(split_path),'root_protocol_sha256':sha(protocol_path),'locked_evaluation_dataset_sha256':sha(O/'locked_evaluation_dataset.json'),
          'evaluation_gate':{'physically_excluded_from_initial_bundle':True,'required_release_fields':['frozen_policy_sha256','root_release','audit_release'],'no_evaluation_response_before_policy_freeze':True},
          'capture':'Only C/T: all32 postblock residuals at exact fact-end/query semantic anchors plus user_end/prompt_end; uint16 BF16, alias positions deduplicated.',
          'OFF_evidence':'enable_thinking=False; exact rendered template and generated IDs preserved; visible think-tag outputs excluded. No API reasoning_tokens telemetry exists for local generation.',
          'budgets':{'all_full_generations':4000,'teacher_forced_or_gradient_forwards':12000,'owned_active_GPU_hours':6,'checkpoint_primary_inputs':50},
          'raw_grid':{'max_train_TSP_worlds':4,'max_families':2,'layers':list(range(32)),'groups':['cue_fact_end','query_end','prompt_end','multi_fact_ends_query'],'alpha':1,'max_primary_generations':512,'additional_semantic_or_decode_generations':128},
          'SAE':{'max_layers':4,'K':[50,100],'feature_counts':[1,4,16,64],'doses':[.25,.5,1.],'minimum_actual_diagnostics':'Full SAE contrast, error-only and multi-feature generated interventions even when transfer quality is poor; interpretation limited.','max_selected_validation_policies_per_family':2,'validation_inadequate':'No search-selected generalization claim; natural dose1 fixed diagnostic or individual oracle only.'},
          'root_operational_target':{'train_TSP':10,'train_contexts':3,'validation_TSP':5,'validation_contexts':2,'statistical_power_guaranteed':False},
          'exploratory_rule':{'train_TSP_min':2,'train_contexts_prefer':2,'validation_TSP_min':1,'insufficient_counts':'Report every tested setting; no broad generalization claim; evaluation still excluded from fitting/selection.'},
          'checkpoint_transport':'At most50 primary inputs, archive rows+new state files with SHA and local ACK before continuing. Interrupted unrecovered work excluded.',
          'worker_base_source_sha256':sha(base_source),'worker_base_patch':'Lower only hardware capacity assertion70GiB to20GiB for allowed H100/L4 fallback; model weights/dtype/device flags unchanged.',
          'worker_base_sha256':sha(B/'worker_base.py'),'official_encoder_sha256':sha(B/'official_encoder.py'),'SAE_catalog_sha256':sha(B/'SAE_catalog.json')}
    dump(O/'baseline_plan.json',plan);shutil.copy2(O/'baseline_plan.json',B/'baseline_plan.json')
    dump(O/'preparation_receipt.json',{'source_dataset_sha256':sha(DATA),'dataset_sha256':sha(B/'dataset.json'),'plan_sha256':sha(O/'baseline_plan.json'),'worlds':161,'cases':644,'phase1_cases':560,'locked_evaluation_cases':84,'splits':by_split,'operator_distribution':operator_distribution,'responses_generated':0})
    dump(O/'pre_response_amendment.json',{'previous_draft_plan_sha256':previous,'amended_plan_sha256':sha(O/'baseline_plan.json'),'responses_generated_at_amendment':0,'reason':'Exact-load root frozen split/protocol; dev560 physically separate from locked84; evaluation release gate fixed before inference.'})
    print(json.dumps({'plan_sha256':sha(O/'baseline_plan.json'),'worlds':161,'phase1_cases':560,'locked_evaluation_cases':84,'splits':by_split,'operator_distribution':operator_distribution}))

if __name__=='__main__':main()
