"""Offline six-model counts and original-wording, observed-once evidence subset.

Default export fails closed until every fixed primary response and completion
artifact is present. --check-only validates available snapshots and writes only
all720_readiness.json; missing/partial stages never become zero-count results.
No API, model loading, new adjudication, feature selection, or dataset rewriting.
"""
from __future__ import annotations
import argparse, collections, copy, csv, datetime, functools, hashlib, importlib.util, io, json, re, sys, uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_SHA = '07e241427bd467cae8f2c0047643cfc51cf427e1e57757ca9de07ab0fbf05f93'
API_MODELS = ['anthropic/claude-haiku-5.5','x-ai/grok-4.3','mistralai/mistral-medium-3-5','z-ai/glm-5.2']
NATIVE_MODELS = ['27b','9b']
PARTITIONS = ['new_discovery','new_template_holdout']
STRICT_SYSTEM = 'Answer using the supplied records and rules. Return only FINAL: followed by the requested number, name, or comma-separated labels. Do not include an explanation.'
EXPORTS = ['all720_model_counts.csv','all720_overlap.json','types_all_models.csv','observed_once_evidence_dataset.json']


class IntegrityError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise IntegrityError(message)


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


@functools.lru_cache(maxsize=None)
def label(path):
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def write_atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    temp.write_bytes(value)
    temp.replace(path)


def as_json(value):
    return (json.dumps(value,ensure_ascii=False,indent=2)+'\n').encode('utf-8')


def csv_bytes(rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader(); writer.writerows(rows)
    return stream.getvalue().encode('utf-8-sig')


def extract_content(message):
    content = message.get('content','')
    if isinstance(content,str):
        return content.strip()
    if isinstance(content,list):
        return '\n'.join(x.get('text','') if isinstance(x,dict) else x for x in content
                         if isinstance(x,str) or isinstance(x,dict) and isinstance(x.get('text'),str)).strip()
    return str(content or '').strip()


class Study:
    def __init__(self, bank, api_root, qwen_root):
        self.bank_path,self.api_root,self.qwen_root = bank,api_root,qwen_root
        self.sources = {}; self.coverage = []; self.records = {}; self.pending = []
        self.bank = self.json(bank,required=True)
        require(self.sources[label(bank)]['sha256']==DATA_SHA,'Frozen bank bytes changed')
        self.worlds = {w['world_id']:w for w in self.bank['worlds']}
        self.cases = {c['case_id']:c for c in self.bank['cases']}
        require(len(self.worlds)==720 and len(self.cases)==5760,'Frozen bank dimensions changed')
        require(collections.Counter(w['partition']for w in self.worlds.values())=={'new_discovery':480,'new_template_holdout':240},'Bank partitions differ')
        self.api_plan = self.json(api_root/'run_plan.json',required=True)
        require(self.api_plan['dataset_sha256']==DATA_SHA and self.api_plan['models']==API_MODELS,'API panel/source differs')
        self.native_plan = self.json(qwen_root/'baseline_plan.json',required=True)
        require(self.native_plan['source_dataset_sha256']==DATA_SHA and self.native_plan['model_order']==NATIVE_MODELS,'Native panel/source differs')
        require(self.native_plan['system']==STRICT_SYSTEM and self.native_plan['max_new_tokens']==64 and self.native_plan['thinking']is False and self.native_plan['do_sample']is False,'Wrong native primary protocol, possibly the retired format pilot')
        worker = qwen_root/'worker.py'
        raw = self.bytes(worker,required=True)
        require(sha_bytes(raw)==self.native_plan['worker_sha256'],'Recovered Native worker changed')
        spec = importlib.util.spec_from_file_location('ctor_frozen_grader_for_summary',worker)
        module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        self.grade = module.grade  # Definitions only: no Native/model instantiation.
        discovery = self.json(qwen_root/'dataset.json',required=True)
        require(self.sources[label(qwen_root/'dataset.json')]['sha256']==self.native_plan['dataset_sha256'],'Native discovery payload changed')
        require(len(discovery['worlds'])==480 and all(w['partition']=='new_discovery'for w in discovery['worlds']),'Wrong native discovery payload')
        require(all(self.cases.get(c['case_id'])==c for c in discovery['cases']),'Native discovery questions differ from original bank')
        self.model_ids = {m:m for m in API_MODELS}|{k:self.native_plan['models'][k]['id']for k in NATIVE_MODELS}
        self.native_receipts={}
        for key in NATIVE_MODELS:
            receipt=self.json(qwen_root/f'model_receipt_{key}.json')
            if receipt is not None:
                require(receipt['model']==self.native_plan['models'][key],'Native model/revision receipt differs')
                require(receipt['baseline_plan_sha256']==self.sources[label(qwen_root/'baseline_plan.json')]['sha256'],'Native runtime used a different primary plan')
                require(receipt['unquantized_BF16']is True and receipt['CPU_offload']is False and receipt['thinking']is False and receipt['sampling']is False,'Native runtime protocol differs')
                require(receipt['transformers']==self.native_plan['software']['transformers'],'Native Transformers pin differs')
            self.native_receipts[key]=receipt

    def bytes(self,path,required=False):
        if not path.exists():
            if required:
                raise IntegrityError('Missing required frozen metadata: '+label(path))
            self.pending.append('Missing '+label(path));return None
        raw = path.read_bytes()
        self.sources[label(path)]={'sha256':sha_bytes(raw),'bytes':len(raw)}
        return raw

    def json(self,path,required=False):
        raw = self.bytes(path,required)
        return json.loads(raw) if raw is not None else None

    def jsonl(self,path):
        raw = self.bytes(path)
        if raw is None:
            return [],False
        complete = not raw or raw.endswith(b'\n')
        parsed = raw if complete else raw.rsplit(b'\n',1)[0] if b'\n'in raw else b''
        if not complete:
            self.pending.append('Unfinished terminal JSONL line: '+label(path))
        result=[]
        for lineno,line in enumerate(parsed.splitlines(),1):
            if line.strip():
                try:result.append((json.loads(line),lineno))
                except json.JSONDecodeError as exc:raise IntegrityError(f'{label(path)}:{lineno}: invalid complete JSON line')from exc
        self.sources[label(path)].update(rows=len(result),complete_terminal_line=complete)
        return result,complete

    def expected(self,partition,roles=('control','trap')):
        return {cid:c for cid,c in self.cases.items()if c['partition']==partition and c['role']in roles
                and(c['role']=='counterfactual'or c['variant']==0)}

    def check_row(self,row,case,model,partition):
        for field in('case_id','world_id','family','role','variant'):
            require(row.get(field)==case[field],f'{model}/{row.get("case_id")}: {field} mismatch')
        require(row['model']==model and case['partition']==partition,'Model/partition mismatch')
        if 'partition'in row:
            require(row['partition']==partition,'Recorded partition differs from original case')

    def add(self,model,partition,row,case,valid,path,line,extra=None):
        key=(model,partition,case['case_id'])
        require(key not in self.records,'Duplicate primary record '+str(key))
        self.records[key]={'model_key':model,'partition':partition,'case_id':case['case_id'],
            'world_id':case['world_id'],'family':case['family'],'role':case['role'],
            'valid':bool(valid),'outcome':row['grade']['outcome'],'row':row,
            'source':{'path':label(path),'sha256':self.sources[label(path)]['sha256'],'line':line,
                      'source_query_id':row.get('job_id',case['case_id']),
                      'query_id_kind':'API frozen job_id'if model in API_MODELS else'native case_id within model/partition primary file',
                      **(extra or {})}}

    def load_api(self,stage,partition):
        folder=self.api_root/('stage_'+stage); expected=self.expected(partition)
        frozen=self.json(folder/'jobs.json',required=True)
        require(frozen['run_plan_sha256']==self.sources[label(self.api_root/'run_plan.json')]['sha256'],'API jobs reference a different plan')
        jobs={j['job_id']:j for j in frozen['jobs']}
        require(len(jobs)==len(expected)*4==len(frozen['jobs']),'Wrong/duplicate API fixed jobs')
        for jid,j in jobs.items():
            require(j['model']in API_MODELS and j['case']==expected.get(j['case']['case_id']),'API job outside exact original v0 C/T bank')
            require(jid==f'{stage}|{j["model"]}|{j["case"]["case_id"]}|0'and j.get('replicate',0)==0,'Wrong API primary query identity')
        request_rows,request_terminal=self.jsonl(folder/'requests.jsonl');requests=collections.defaultdict(list)
        for r,line in request_rows:
            jid=r['job_id'];require(jid in jobs,'Request outside frozen API jobs');job=jobs[jid];p=r['payload']
            require(p['model']==job['model']and p['messages']==[{'role':'system','content':self.api_plan['system']},{'role':'user','content':job['case']['question']}],'API question/system changed')
            require(p.get('reasoning')=={'enabled':False,'effort':'none'}and p.get('max_tokens')==1024,'API OFF/budget differs')
            provider=p['provider'];route=self.api_plan['routes'][job['model']]
            require(provider.get('only')==[route['tag']]and provider.get('require_parameters')is True and provider.get('allow_fallbacks')is False,'API pinned-provider policy differs')
            requests[jid].append(line)
        raw_rows,raw_terminal=self.jsonl(folder/'raw_api_responses.jsonl');raws={}
        for r,line in raw_rows:
            require(r['job_id']in jobs and r['job_id']not in raws,'Unknown/duplicate raw API record')
            raws[r['job_id']]=(r['response'],line)
        response_rows,response_terminal=self.jsonl(folder/'responses.jsonl');seen=set();counts=collections.Counter()
        for r,line in response_rows:
            jid=r['job_id'];require(jid in jobs and jid not in seen,'Unknown/duplicate API response query');seen.add(jid)
            job=jobs[jid];case=expected[job['case']['case_id']];model=job['model'];self.check_row(r,case,model,partition)
            require(requests[jid],'API response lacks original request')
            valid=r['status']=='ok'and r.get('finish_reason')!='length'and bool(r.get('response','').strip())
            if r['status']=='ok':
                ev=r['off_evidence'];require(ev.get('reasoning_tokens')==0 and not ev.get('trace_fields')and not ev.get('visible_thinking_tags'),'Invalid API OFF evidence counted OK')
                require(r['provider']==self.api_plan['routes'][model]['provider_name'],'API provider differs')
                require(jid in raws,'OK API response lacks raw record')
                raw,_=raws[jid];choice=raw['choices'][0];msg=choice['message'];usage=raw.get('usage')or{}
                rt=(usage.get('completion_tokens_details')or{}).get('reasoning_tokens',usage.get('reasoning_tokens'))
                require(rt==0 and raw.get('provider')==r['provider'],'Raw API provider/OFF differs')
                require(not any(msg.get(k)for k in('reasoning','reasoning_content','reasoning_details'))and not re.search(r'</?(?:think|analysis|thinking)\b',extract_content(msg),re.I),'Raw API trace present')
                require(extract_content(msg)==r['response']and choice.get('finish_reason')==r.get('finish_reason'),'Raw/processed API response differs')
                require(self.grade(case['answer_spec'],r['response'],r.get('finish_reason')=='length')['outcome']==r['grade']['outcome'],'API primary grade does not match frozen exact parser')
            self.add(model,partition,r,case,valid,folder/'responses.jsonl',line,
                     {'request_file':label(folder/'requests.jsonl'),'request_sha256':self.sources[label(folder/'requests.jsonl')]['sha256'],
                      'request_lines':requests[jid],'raw_file':label(folder/'raw_api_responses.jsonl'),
                      'raw_sha256':self.sources[label(folder/'raw_api_responses.jsonl')]['sha256'],
                      'raw_line':raws[jid][1]if jid in raws else None,'generation_id':r.get('generation_id')})
            counts[model]+=1
        for model in API_MODELS:
            missing=[cid for cid in expected if f'{stage}|{model}|{cid}|0'not in seen]
            complete=not missing and request_terminal and raw_terminal and response_terminal
            self.coverage.append({'model_key':model,'model_id':model,'partition':partition,'stage':stage,
                'expected_primary_responses':len(expected),'observed_primary_responses':counts[model],
                'missing_primary_responses':len(missing),'missing_examples':missing[:3],'complete':complete,
                'counterfactual_expected':0,'completion_marker':'exact frozen job coverage + complete source JSONL snapshots'})

    def load_native(self,key,partition):
        discovery=partition=='new_discovery';folder=self.qwen_root/('run'if discovery else'holdout')/key
        expected=self.expected(partition,('control','trap')if discovery else('control','trap','counterfactual'))
        path=folder/'baseline.jsonl';rowlist,terminal=self.jsonl(path);seen=set();completion=self.json(folder/('baseline_complete.json'if discovery else'complete.json'))
        prompts=self.json(folder/'prompts.json')
        for r,line in rowlist:
            cid=r['case_id'];require(cid in expected and cid not in seen,'Unknown/duplicate native primary case');seen.add(cid);case=expected[cid]
            self.check_row(r,case,key,partition)
            if discovery:require(r['analysis_split']==self.native_plan['world_splits'][case['world_id']],'Wrong discovery analysis split')
            thinking=bool(re.search(r'</?(?:think|analysis|thinking)\b',r.get('response',''),re.I))
            valid=bool(r.get('response','').strip())and not r['truncated']and not thinking
            require(valid==r['valid']and thinking==r['visible_thinking_tags'],'Native endpoint validity differs from frozen rules')
            require(len(r['generated_ids'])<=64,'Supplemental generation mixed into native primary')
            require(self.grade(case['answer_spec'],r['response'],r['truncated'])['outcome']==r['grade']['outcome'],'Native primary grade differs')
            if prompts is not None:
                require(cid in prompts,'Native question lacks prompt provenance');prompt=prompts[cid]
                require(prompt['text'].count(case['question'])==1 and STRICT_SYSTEM in prompt['text'],'Native question/system differs from frozen original')
                require(len(prompt['input_ids'])==r['prompt_tokens'],'Native prompt length differs')
            self.add(key,partition,r,case,valid,path,line,{'prompt_file':label(folder/'prompts.json'),
                'prompt_file_sha256':self.sources.get(label(folder/'prompts.json'),{}).get('sha256'),
                'native_model_revision':self.native_plan['models'][key]['revision']})
        if completion is not None:
            require(completion['model']==key and completion['baseline_sha256']==self.sources.get(label(path),{}).get('sha256'),'Native completion/baseline SHA differs')
            require(completion['inputs'if discovery else'actual_primary_baseline_generations']==len(expected),'Native completion has wrong input count')
            calculated={w['world_id']for w,c,t in self.pairs(key,partition)if self.is_tsp(c,t)}
            if discovery:
                require(completion['holdout_used']is False,'Discovery completion used heldout')
                require(set(completion['TSP_worlds'])==calculated,'Native discovery completion TSP identities differ')
            else:
                require(completion['metrics']['ALL']['baseline_TSP']==len(calculated)and set(completion['metrics']['ALL']['TSP_worlds'])==calculated,'Native final completion TSP identities differ')
        missing=sorted(set(expected)-seen);complete=not missing and terminal and completion is not None and prompts is not None and self.native_receipts[key]is not None
        self.coverage.append({'model_key':key,'model_id':self.model_ids[key],'partition':partition,
            'stage':'native_discovery'if discovery else'native_holdout','expected_primary_responses':len(expected),
            'observed_primary_responses':len(seen),'missing_primary_responses':len(missing),'missing_examples':missing[:3],
            'complete':complete,'counterfactual_expected':0 if discovery else 240,
            'runtime_receipt_present':self.native_receipts[key]is not None,
            'completion_marker':label(folder/('baseline_complete.json'if discovery else'complete.json'))})

    def pairs(self,model,partition=None,family=None):
        result=[]
        for wid,world in self.worlds.items():
            if partition is not None and world['partition']!=partition or family is not None and world['family']!=family:
                continue
            cc=[self.records.get((model,world['partition'],f'{wid}__v0_{role}'))for role in('control','trap')]
            if all(cc):result.append((world,*cc))
        return result

    @staticmethod
    def is_tsp(control,trap):
        return control['valid']and trap['valid']and control['outcome']=='correct'and trap['outcome']=='lure'

    def count(self,model,partition=None,family=None):
        pairs=self.pairs(model,partition,family);worlds=[w for w in self.worlds.values()if(partition is None or w['partition']==partition)and(family is None or w['family']==family)]
        records=[r for(m,p,_),r in self.records.items()if m==model and(partition is None or p==partition)and(family is None or r['family']==family)]
        cc=collections.Counter()
        for _,control,trap in pairs:
            cc['valid_pairs']+=control['valid']and trap['valid'];cc['TSP']+=self.is_tsp(control,trap)
            cc['graded_pairs']+=control['valid']and trap['valid']and control['outcome']in('correct','lure','other_incorrect')and trap['outcome']in('correct','lure','other_incorrect')
            for role,r in(('control',control),('trap',trap)):
                cc[role+'_correct']+=r['valid']and r['outcome']=='correct';cc[role+'_lure']+=r['valid']and r['outcome']=='lure';cc[role+'_invalid']+=not r['valid']
                cc[role+'_other_incorrect']+=r['valid']and r['outcome']=='other_incorrect'
                cc[role+'_manual_review']+=r['valid']and r['outcome']=='manual_review'
            cc['trap_lure_control_not_correct']+=trap['valid']and trap['outcome']=='lure'and not(control['valid']and control['outcome']=='correct')
        cf=[r for r in records if r['role']=='counterfactual']
        return {'model':self.model_ids[model],'model_key':model,'group':'api'if model in API_MODELS else'native',
            'partition':partition or'all720','family':family or'ALL','worlds':len(worlds),'received_pairs':len(pairs),
            'C_T_responses':sum(r['role']in('control','trap')for r in records),'counterfactual_responses':sum(r['role']=='counterfactual'for r in records),
            'total_primary_responses':len(records),'valid_pairs':cc['valid_pairs'],'graded_pairs':cc['graded_pairs'],
            'counterfactual_correct':sum(r['valid']and r['outcome']=='correct'for r in cf),
            'counterfactual_lure':sum(r['valid']and r['outcome']=='lure'for r in cf),
            'counterfactual_invalid':sum(not r['valid']for r in cf),
            **{k:cc[k]for k in('control_correct','control_lure','control_other_incorrect','control_manual_review','control_invalid','trap_correct','trap_lure','trap_other_incorrect','trap_manual_review','trap_invalid','trap_lure_control_not_correct','TSP')},
            'TSP_rate_all_worlds':cc['TSP']/len(worlds)if worlds else None,
            'TSP_rate_among_control_correct':cc['TSP']/cc['control_correct']if cc['control_correct']else None}

    def load(self):
        self.load_api('initial','new_discovery');self.load_api('holdout','new_template_holdout')
        for key in NATIVE_MODELS:
            for partition in PARTITIONS:self.load_native(key,partition)
        return self


CAVEATS = [
    'Primary counts use only original variant0 independently prompted C/T pairs: APIinitial+holdout; native strict primary64 baseline. Pilots, extensions, repeats and steering are excluded.',
    'TSP requires the SAME model to give a valid correct control and the designated lure on its paired trap. Trap-lure counts alone are different.',
    'API uses the concise system,1024tokens,provider-default sampling; native uses strict-answer system,64tokens,greedy nativeBF16. Cross-panel intersections are descriptive, not a pure capability ranking.',
    'OFF is a setting/telemetry condition and does not prove absence of internal reasoning or visible explanatory prose.',
    'An observed-once subset is selected on these six models; it is not a model-holdout generalization test, a formal new dataset version, or a stability/causal-mechanism claim.',
    'Context/template siblings are clustered; forms, variants, repeated outputs, model-world pairs and unique worlds are not interchangeable sample counts.',
    'Response counts describe retained included primary records, not all execution attempts. Excluded failed/unrecovered native attempts have a separate compute ledger; their unknown outcomes are not inferred from runtime status or identity policies.',
]


def api_confirmation_metadata(study):
    path=study.api_root/'report/followup.json'
    if not path.exists():return None
    items=study.json(path)
    require(isinstance(items,list),'Unexpected API confirmation schema')
    for item in items:
        require(item['model']in API_MODELS and item['world_id']in study.worlds,'Unknown API confirmation model/world')
        require(study.worlds[item['world_id']]['partition']=='new_discovery','Confirmation must not be promoted from final test')
    return {'scope':'Selected API discovery confirmation subset only; not used for subset inclusion or primary counts.',
        'selected_model_worlds':len(items),'exact_TSP_3of3':sum(bool(x['exact_TSP_3of3'])for x in items),
        'exact_TSP_3of3_CF_Pcorrect':sum(bool(x['exact_stable_CF_P'])for x in items),
        'source_file':label(path),'source_sha256':study.sources[label(path)]['sha256']}


def summarize(study):
    """Only callable for the complete panel; no missing stage is a zero."""
    require(len(study.coverage)==12 and all(c['complete']for c in study.coverage),'Refuse final export: fixed panel incomplete')
    models=API_MODELS+NATIVE_MODELS
    for model in models:
        require(len(study.pairs(model))==720,'Refuse final export: missing matched pairs')
        rows=[r for(m,_,_),r in study.records.items()if m==model]
        require(len(rows)==(1440 if model in API_MODELS else 1680),'Wrong full-bank primary-response denominator')
    model_counts=[study.count(model,partition)for partition in PARTITIONS+[None]for model in models]
    type_counts=[study.count(model,partition,family)for partition in PARTITIONS+[None]for family in study.bank['families']for model in models]
    hits={model:{w['world_id']for w,c,t in study.pairs(model)if study.is_tsp(c,t)}for model in models}
    api_union=set().union(*(hits[m]for m in API_MODELS));native_union=set().union(*(hits[m]for m in NATIVE_MODELS));union=api_union|native_union
    confirmation=api_confirmation_metadata(study)
    by_partition={}
    for partition in PARTITIONS+['all720']:
        ids={wid for wid,w in study.worlds.items()if partition=='all720'or w['partition']==partition}
        au,nu=api_union&ids,native_union&ids
        by_partition[partition]={'worlds':len(ids),'unique_TSP_any_of_6':len(union&ids),
            'TSP_model_worlds':sum(len(hits[m]&ids)for m in models),'unique_API_TSP':len(au),
            'unique_native_TSP':len(nu),'API_native_intersection':len(au&nu),
            'API_native_intersection_world_ids':sorted(au&nu),
            'model_TSP_world_ids':{study.model_ids[m]:sorted(hits[m]&ids)for m in models}}
    pairwise=[]
    for index,a in enumerate(models):
        for b in models[index+1:]:
            pairwise.append({'model_a':study.model_ids[a],'model_b':study.model_ids[b],
                'intersection_unique_worlds':len(hits[a]&hits[b]),'world_ids':sorted(hits[a]&hits[b])})
    evidence=[]
    for model in models:
        for world,control,trap in study.pairs(model):
            if not study.is_tsp(control,trap):continue
            def endpoint(record):
                row=record['row']
                return {'case_id':record['case_id'],'role':record['role'],'partition':record['partition'],
                    'response':row['response'],'grade':row['grade'],'valid':record['valid'],
                    'finish_reason':row.get('finish_reason'),'truncated':row.get('truncated',row.get('finish_reason')=='length'),
                    'off_evidence':row.get('off_evidence',{'enable_thinking':False,'visible_thinking_tags':row.get('visible_thinking_tags')}),
                    'generated_ids':row.get('generated_ids'),'source':record['source']}
            evidence.append({'world_id':world['world_id'],'family':world['family'],'partition':world['partition'],
                'model':study.model_ids[model],'model_key':model,'group':'api'if model in API_MODELS else'native',
                'included_primary_pairs':1,'TSP_rule':'validCcorrect_AND_validTdesignatedlure_same_model',
                'control':endpoint(control),'trap':endpoint(trap)})
    subset_worlds=[copy.deepcopy(w)for w in study.bank['worlds']if w['world_id']in union]
    subset_cases=[copy.deepcopy(c)for c in study.bank['cases']if c['world_id']in union and c['variant']==0 and c['role']in('control','trap')]
    require(len(subset_cases)==2*len(subset_worlds),'Evidence subset must contain exactly originalv0C/T per world')
    common={'generated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'status':'complete','parent_dataset':study.bank['name'],'parent_version':study.bank['version'],
        'parent_dataset_sha256':DATA_SHA,'caveats':CAVEATS,
        'analysis_script':{'path':label(Path(__file__)),'sha256':sha_bytes(Path(__file__).read_bytes())},
        'protocol_profiles':{'api':{'system':study.api_plan['system'],'max_tokens':1024,'sampling':study.api_plan['sampling'],
             'OFF':'Requested disabled/none plus per-response zero reasoning telemetry and no traces; pinned provider route.',
             'service_limitations':study.api_plan.get('limitations',[])},
             'native':{'system':study.native_plan['system'],'max_new_tokens':64,'sampling':'greedy do_sample=False',
             'dtype':'native BF16','enable_thinking':False,'models':{k:{'id':study.native_plan['models'][k]['id'],
                 'revision':study.native_plan['models'][k]['revision']}for k in NATIVE_MODELS},
             'recorded_runtime_receipts':getattr(study,'native_receipts',{})}},
        'source_manifest':study.sources,'API_confirmation_separate':confirmation}
    overlap={**common,'by_partition':by_partition,'pairwise_overlap':pairwise,
        'all720_TSP_models_by_world':{wid:[study.model_ids[m]for m in models if wid in hits[m]]for wid in sorted(union)}}
    subset={**common,'artifact_kind':'derived_observed_once_evidence_subset','not_a_formal_dataset_version':True,
        'name':study.bank['name']+' observed-once evidence subset',
        'inclusion':'At leastone ofthe sixfixedmodels hasasingleprimary strictTSP onthisoriginalworld. No wordingchange orrepeat-stabilityrequirement.',
        'counts':{'unique_worlds':len(subset_worlds),'original_v0_C_T_forms':len(subset_cases),
                  'TSP_model_worlds':len(evidence),'by_family':dict(collections.Counter(w['family']for w in subset_worlds)),
                  'by_partition':dict(collections.Counter(w['partition']for w in subset_worlds))},
        'worlds':subset_worlds,'cases':subset_cases,'observations':evidence,
        'wording_and_labels':'Originalworldmetadata andoriginalv0C/T objects copiedverbatim. Originalworldmetadata mayincludeCFdefinitionfields; onlyC/Tquestionformsareexported.'}
    return model_counts,type_counts,overlap,subset


def readiness(study):
    complete=len(study.coverage)==12 and all(c['complete']for c in study.coverage)
    completed_counts=[]
    for item in study.coverage:
        if item['complete']:completed_counts.append(study.count(item['model_key'],item['partition']))
    return {'generated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'status':'complete'if complete else'incomplete','final_exports_written':False,
        'dataset_sha256':DATA_SHA,'coverage':study.coverage,'pending':sorted(set(study.pending)),
        'analysis_script_sha256':sha_bytes(Path(__file__).read_bytes()),
        'counts_for_completed_stages_only':completed_counts,
        'missing_stages_are_not_zero_counts':True,'source_manifest':study.sources}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank',type=Path,default=ROOT/'experiments/assets/ct_or_clear_v03_20261115/dataset.json')
    parser.add_argument('--api-root',type=Path,default=ROOT/'results/ct_or_clear_v03_frontier_20261115')
    parser.add_argument('--qwen-root',type=Path,default=ROOT/'results/ct_or_clear_v03_qwen_sae_20261115/strict/recovered')
    parser.add_argument('--output',type=Path,default=ROOT/'results/ct_or_clear_v03_integrated_20261115')
    parser.add_argument('--check-only',action='store_true',help='Validate snapshots; never write the four final exports')
    parser.add_argument('--compute-ledger',type=Path,default=ROOT/'results/ct_or_clear_v03_integrated_20261115/native_compute_ledger.json',help='Optional separate root ledger; never supplies missing outcomes')
    args=parser.parse_args(argv)
    try:
        study=Study(args.bank,args.api_root,args.qwen_root).load();status=readiness(study)
        if status['status']=='complete'and not args.check_only:
            counts,types,overlap,subset=summarize(study)
            ledger=study.json(args.compute_ledger)if args.compute_ledger.exists()else None
            for artifact in(overlap,subset):
                artifact['execution_attempt_ledger']=({'path':label(args.compute_ledger),'sha256':study.sources[label(args.compute_ledger)]['sha256'],'ledger':ledger}
                    if ledger is not None else{'status':'separate_ledger_not_embedded','attempt_count_not_estimated_from_retained_rows':True})
            artifacts=dict(zip(EXPORTS,[csv_bytes(counts),as_json(overlap),csv_bytes(types),as_json(subset)]))
            for name,value in artifacts.items():write_atomic(args.output/name,value)
            status.update(final_exports_written=True,export_sha256={name:sha_bytes(value)for name,value in artifacts.items()})
            status['source_manifest']=study.sources
        write_atomic(args.output/'all720_readiness.json',as_json(status))
        print(json.dumps({'status':status['status'],'complete_stages':sum(c['complete']for c in study.coverage),
            'stages':len(study.coverage),'final_exports_written':status['final_exports_written'],
            'readiness_file':label(args.output/'all720_readiness.json')},ensure_ascii=False))
        return 0 if args.check_only or status['status']=='complete' else 2
    except (IntegrityError,KeyError,ValueError,FileNotFoundError)as exc:
        status={'status':'integrity_error','final_exports_written':False,'error':str(exc),'error_type':type(exc).__name__}
        write_atomic(args.output/'all720_readiness.json',as_json(status));print(json.dumps(status,ensure_ascii=False));return 1


if __name__=='__main__':
    raise SystemExit(main())
