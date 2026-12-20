"""CPU-only, fail-closed selection using actual generated answers and safety.

Run `shortlist` after development or `final` after completed calibration.
Neither operation reads the locked-final input text or response files.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,ast,hashlib,json,re
from fractions import Fraction

ROOT=Path(__file__).resolve().parents[1]
O=ROOT/'results/ct_or_clear_9b_small_steering_20261116'
B=ROOT/'_workspace/ct_or_clear_9b_small_steering_20261116/bundle'
RUN=O/'verified_remote/run'
read=lambda p:json.loads(p.read_text(encoding='utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
PLAN=read(B/'baseline_plan.json')
grade_ns={'re':re,'Fraction':Fraction}
tree=ast.parse((B/'native_base.py').read_text(encoding='utf8'))
exec(compile(ast.Module(body=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in ('normalize','canonical','extract_final','grade')],type_ignores=[]),'frozen_grader','exec'),grade_ns)
grade=grade_ns['grade']
WINDOW_RANK={k:i for i,k in enumerate(PLAN['selection']['window_order'])}

def dump_once(path,obj):
    data=(json.dumps(obj,ensure_ascii=False,indent=2)+'\n').encode('utf8')
    assert not path.exists(),f'Refuse to replace frozen metadata: {path}'
    path.write_bytes(data)

def no_future_outputs(stage):
    for folder in (RUN/'final', O/'verified_remote/run/final'):
        assert not any(folder.rglob('*.jsonl')) if folder.exists() else True
    if stage=='shortlist':
        folder=RUN/'calibration';assert not any(folder.rglob('*.jsonl')) if folder.exists() else True

def load_rows(path,data,kind='baseline',frozen_policy_sha256=None):
    cases={c['case_id']:c for c in data['cases']}
    assert len(cases)==len(data['cases'])
    world_roles={}
    for c in cases.values():
        assert c['role'] not in world_roles.setdefault(c['world_id'],set());world_roles[c['world_id']].add(c['role'])
    assert all(v==set(ROLES) for v in world_roles.values())
    rows=[json.loads(x) for x in path.read_text(encoding='utf8').splitlines() if x.strip()]
    assert len(rows)==len(cases) and {r['case_id'] for r in rows}==set(cases)
    assert len({r['case_id'] for r in rows})==len(rows)
    stop=read(RUN/'tokenizer_receipt.json')['stop_token_ids']
    frozen_tokenizer=O/'transport/snapshots/0000_qa_complete/run/tokenizer_receipt.json'
    assert sha(RUN/'tokenizer_receipt.json')==sha(frozen_tokenizer)
    assert stop==read(frozen_tokenizer)['stop_token_ids']
    for r in rows:
        c=cases[r['case_id']]
        assert all(r[k]==c[k] for k in ('world_id','family','role','analysis_split'))
        assert r['primary'] is True and r['output_cap']==64 and r['model']=='9b'
        if kind=='baseline':assert r['policy'] is None and r['control']=='SAE_fixed'
        else:
            assert r['policy'] is not None and r['control']=='SAE_fixed'
            if frozen_policy_sha256 is not None:assert r['frozen_policy_sha256']==frozen_policy_sha256
        ids=r['generated_ids'];assert len(ids)<=64
        eos=bool(ids and ids[-1] in stop);trunc=len(ids)>=64 and not eos
        think=bool(re.search(r'</?(?:think|analysis|thinking)\b',r['response'],re.I))
        g=grade(c['answer_spec'],r['response'],trunc)
        transport=bool(r['response'].strip()) and not trunc and not think
        valid=transport and eos and g['outcome'] in ('correct','lure','other_incorrect')
        assert r['grade']==g and r['valid']==valid and r['transport_valid']==transport
        assert r['eos_terminated']==eos and r['truncated']==trunc and r['visible_thinking_tags']==think
    return {r['case_id']:r for r in rows}

def stage_gate(stage,data_path):
    job=read(RUN/'configs'/stage/'job.json');go=read(RUN/'configs'/stage/'GO.json')
    assert go['root_release'] and go['audit_release'] and go['job_sha256']==sha(RUN/'configs'/stage/'job.json')
    assert job['stage']==stage and job['code_sha256']==sha(B/'worker.py')
    assert go['code_sha256']==sha(B/'worker.py') and job['protocol_sha256']==sha(B/'baseline_plan.json')
    assert job['execution_manifest_sha256']==sha(B/'execution_manifest.json')
    assert job['source_root_protocol_sha256']==sha(O/'root_protocol.json')==sha(B/'root_protocol.json')
    assert job['source_fresh_split_sha256']==sha(O/'root_fresh_split.json')==sha(B/'root_fresh_split.json')
    for name,p in read(B/'execution_manifest.json').items():assert sha(B/name)==p['sha256']
    assert job['dataset_sha256']==sha(data_path)
    assert (RUN/stage/'complete.json').exists()
    if stage=='calibration':
        policy=O/'development_policy_freeze.json'
        assert job['frozen_policy_sha256']==sha(policy) and job['policies']==read(policy)['policies']
        assert read(RUN/stage/'complete.json')['frozen_policy_sha256']==sha(policy)
    return job

def assess(base,edited,policy,allowed_roles):
    assert set(base)==set(edited)
    by={}
    for r in base.values():by.setdefault(r['world_id'],{})[r['role']]=r
    tsp={w for w,p in by.items() if p['control']['valid'] and p['control']['grade']['outcome']=='correct'
         and p['trap']['valid'] and p['trap']['grade']['outcome']=='lure'}
    corrected=[];harm={role:[] for role in allowed_roles};all_valid=True;gated=[]
    for key,r in edited.items():
        original=base[key];assert r['policy']==policy and r['control']=='SAE_fixed'
        if not r['valid'] or not r['eos_terminated']:all_valid=False
        if original['role'] in harm and original['valid'] and original['grade']['outcome']=='correct':
            if not r['valid'] or r['grade']['outcome']!='correct':harm[original['role']].append(key)
        if r['role']=='trap' and r['world_id'] in tsp and r['valid'] and r['grade']['outcome']=='correct':
            corrected.append(r['world_id'])
        if r['edited_steps']>0:gated.append(key)
    eligible=bool(corrected) and not any(harm.values()) and all_valid
    return {'policy':policy,'TSP_worlds':sorted(tsp),'corrected_TSP_worlds':sorted(corrected),
            'corrected_TSP_count':len(corrected),'harm':harm,'all_valid_EOS':all_valid,
            'eligible':eligible,'actually_edited_inputs':len(gated),'inputs':len(edited)}

def ranking(m):
    p=m['policy'];return (-m['corrected_TSP_count'],p['dose'],WINDOW_RANK[p['window']],p['policy_id'])

def metadata():
    return {'created_UTC':datetime.now(timezone.utc).isoformat(),'selector_sha256':sha(Path(__file__)),
            'protocol_sha256':sha(B/'baseline_plan.json'),'root_protocol_sha256':sha(O/'root_protocol.json'),
            'root_fresh_split_sha256':sha(O/'root_fresh_split.json'),
            'fixed_four_vector_sha256':sha(B/'fixed_four_vector.npz'),'no_locked_response_read':True}

def shortlist():
    no_future_outputs('shortlist');data_path=B/'development_dataset.json';stage_gate('development',data_path)
    data=read(data_path);base_path=RUN/'development/baseline.jsonl';base=load_rows(base_path,data)
    metrics=[];sources={str(base_path.relative_to(ROOT)):sha(base_path)}
    expected={p['policy_id']:p for p in PLAN['policies']}
    folders={p.name for p in (RUN/'development/policies').iterdir() if p.is_dir()}
    assert folders==set(expected)
    for ident,p in expected.items():
        path=RUN/'development/policies'/ident/'results.jsonl';edited=load_rows(path,data,'edited')
        metrics.append(assess(base,edited,p,('control','counterfactual','paraphrase')))
        sources[str(path.relative_to(ROOT))]=sha(path)
    eligible=sorted([m for m in metrics if m['eligible']],key=ranking)[:2]
    diagnostic=next(p for p in PLAN['policies'] if p['policy_id']==PLAN['predefined_diagnostic_policy_id'])
    if eligible:
        policies=[dict(m['policy'],evaluation_roles=['candidate_main']) for m in eligible]
        fallback=False
    else:policies=[dict(diagnostic,evaluation_roles=['predefined_diagnostic_only'])];fallback=True
    freeze={**metadata(),'phase':'development_to_calibration','policies':policies,
            'eligible_train_policy_ids':[m['policy']['policy_id'] for m in eligible],
            'main_identity_locked_from_development':fallback,'diagnostic_can_be_promoted':False,
            'predefined_diagnostic_policy':diagnostic,'source_SHA256':sources,'metrics':metrics,
            'maximum_calibration_policies':2}
    path=O/'development_policy_freeze.json';dump_once(path,freeze)
    print(json.dumps({'freeze':str(path.relative_to(ROOT)),'sha256':sha(path),'policies':policies,
                      'main_identity_locked':fallback},ensure_ascii=False))

def final():
    no_future_outputs('final');before=O/'development_policy_freeze.json';previous=read(before)
    assert previous['selector_sha256']==sha(Path(__file__))
    assert previous['protocol_sha256']==sha(B/'baseline_plan.json')
    assert previous['root_protocol_sha256']==sha(O/'root_protocol.json')
    assert previous['root_fresh_split_sha256']==sha(O/'root_fresh_split.json')
    for name,digest in previous['source_SHA256'].items():assert sha(ROOT/name)==digest
    data_path=O/'fresh_calibration_dataset.json';job=stage_gate('calibration',data_path);data=read(data_path)
    base_path=RUN/'calibration/baseline.jsonl';base=load_rows(base_path,data);metrics=[]
    expected_paths={str(RUN/'calibration/policies'/p['policy_id']/'SAE_fixed/results.jsonl') for p in job['policies']}
    assert {str(p) for p in (RUN/'calibration/policies').rglob('results.jsonl')}==expected_paths
    assert {p.name for p in (RUN/'calibration/policies').iterdir() if p.is_dir()}=={p['policy_id'] for p in job['policies']}
    sources={str(base_path.relative_to(ROOT)):sha(base_path)}
    for p in job['policies']:
        path=RUN/'calibration/policies'/p['policy_id']/'SAE_fixed/results.jsonl'
        edited=load_rows(path,data,'edited',job['frozen_policy_sha256']);metrics.append(assess(base,edited,p,ROLES))
        sources[str(path.relative_to(ROOT))]=sha(path)
    eligible=[] if previous['main_identity_locked_from_development'] else sorted([m for m in metrics if m['eligible']],key=ranking)
    main=eligible[0]['policy'] if eligible else None
    diagnostic=dict(previous['predefined_diagnostic_policy'],evaluation_roles=['predefined_diagnostic_only'])
    policies=[]
    if main is not None:
        main=dict(main,evaluation_roles=['selected_main']);policies.append(main)
    if main is not None and main['policy_id']==diagnostic['policy_id']:
        policies[0]['evaluation_roles'].append('predefined_diagnostic_only')
    else:policies.append(diagnostic)
    assert 1<=len(policies)<=2
    freeze={**metadata(),'phase':'calibration_to_locked_final','policies':policies,
            'main_policy':{'kind':'identity'} if main is None else {'kind':'fixed_four_SAE','policy_id':main['policy_id']},
            'development_freeze_sha256':sha(before),'calibration_source_SHA256':sources,'calibration_metrics':metrics,
            'predefined_diagnostic_policy_id':diagnostic['policy_id'],'no_final_retuning':True,
            'final_controls':PLAN['controls'],'policy_frozen_before_final_input_release':True}
    path=O/'frozen_final_policy.json';dump_once(path,freeze)
    print(json.dumps({'freeze':str(path.relative_to(ROOT)),'sha256':sha(path),'main_policy':freeze['main_policy'],
                      'unique_final_policies':len(policies)},ensure_ascii=False))

ROLES=('control','trap','counterfactual','paraphrase')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=['shortlist','final']);args=a.parse_args()
    shortlist() if args.stage=='shortlist' else final()
