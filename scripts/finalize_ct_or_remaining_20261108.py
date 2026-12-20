"""Seal additive observed v1.1 without altering v1 or its execution records."""
import collections
import copy
import csv
import hashlib
import json
from pathlib import Path
import zipfile
from scripts import ct_or_remaining_search_20261108 as search
from scripts import ct_or_observed_dataset_20261108 as data

ROOT=data.ROOT;OUT=search.OUT;RELEASE=search.ASSETS/'release'


def csv_write(path,rows):
    if not rows:return
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)


def source_index():
    indexes={}
    for root in (data.OLD,data.ALT,data.RUN,OUT):
        jobs={j['job_id']:j for p in root.glob('*/jobs.json') for j in data.read(p)['jobs']}
        rows={r['job_id']:r for p in root.glob('*/responses.jsonl') for r in data.jsonl(p)}
        indexes[root.relative_to(ROOT).as_posix()]=(jobs,rows)
    return indexes


def main():
    assert data.read(OUT/'search_complete.json')['complete']
    assert not (OUT/'delivery_manifest.json').exists(),'Do not replace a sealed release'
    pairs=search.collected();initial=search.initial_pairs();worlds=data.original_worlds()
    variants,primary=data.aggregate(pairs);oldids={p['parent_world_id'] for p in initial}
    info=data.publish(pairs,RELEASE,'sealed');indexes=source_index();flat=[]
    def actual(proof):
        source=proof['source'].replace('\\','/')
        root=next(k for k in indexes if source==k or source.startswith(k+'/'))
        jobs,rows=indexes[root];c=jobs[proof['job_id']]['case'];r=rows[proof['job_id']]
        assert data.valid_response(r) and r['generation_id']==proof['generation_id']
        assert r['model']==proof['model'] and r['provider']==proof['provider']
        assert data.textsha(r['response'])==proof['response_sha256']
        return c
    for p in variants:
        for observation in p['observations']:
            c=actual(observation['control']);t=actual(observation['trap'])
            assert c['question']==p['control_question'] and t['question']==p['trap_question']
            assert c['oracle']==t['oracle']==worlds[p['parent_world_id']]['oracle']
            assert c['answer_spec']==t['answer_spec']==worlds[p['parent_world_id']]['answer_spec']
            assert observation['control']['model']==observation['trap']['model']
            assert observation['control']['provider']==observation['trap']['provider']
            if observation['matched_information_control']:assert c['query']==t['query'] and c['atomic_facts']==t['atomic_facts']
            for role in ('control','trap'):
                flat.append(dict(observation[role],parent_world_id=p['parent_world_id'],variant_id=p['variant_id'],role=role,
                    matched_information_control=observation['matched_information_control']))
        p.update(control_query=c['query'],control_atomic_facts=c['atomic_facts'],trap_query=t['query'],
            entailed_addition=t.get('entailed_addition'),rewrite_description=t.get('rewrite_description','Historical preserved wording'))
    key=lambda p:(p['parent_world_id'],data.textsha(p['control_question']),data.textsha(p['trap_question']))
    lookup={key(p):p for p in variants};primary=[lookup[key(p)] for p in primary];byworld={p['parent_world_id']:p for p in primary}
    oldprimary=data.aggregate(initial)[1]
    for p in oldprimary:assert key(p)==key(byworld[p['parent_world_id']]),'Existing primary pair changed'
    core=data.read(RELEASE/'en/core.json')
    info.update(dataset_id='CT-OR-Frontier-Observed-v1.1',version='1.1.0')
    core.update(info)
    for c in core['cases']:
        p=byworld[c['parent_world_id']]
        c.update(dataset_id=info['dataset_id'],scenario_id=c['parent_world_id'],entailed_addition=p.get('entailed_addition'),
            all_observed_models_for_world=sorted({m for v in variants if v['parent_world_id']==c['parent_world_id'] for m in v['models']}))
        if c['role']=='control':c.update(query=p['control_query'],atomic_facts=p['control_atomic_facts'])
        c['paired_query_has_same_logical_target']=True
    data.dump(RELEASE/'en/core.json',core)
    with (RELEASE/'en/public_inputs.jsonl').open('w',encoding='utf-8') as f:
        for c in core['cases']:f.write(json.dumps({k:c[k] for k in ('case_id','scenario_id','family','role','question')},ensure_ascii=False)+'\n')
    data.dump(RELEASE/'observed_variants.json',{'variants':variants})
    data.dump(RELEASE/'observation_evidence.json',{'note':'Exact positive observation links; repeated links are not independent situations.','rows':flat})
    csv_write(RELEASE/'primary_pairs.csv',[{'parent_world_id':p['parent_world_id'],'family':p['family'],'evidence_level':p['evidence_level'],
        'control_question':p['control_question'],'trap_question':p['trap_question'],'gold':p['answer_spec']['gold']['canonical'],
        'designated_lure':p['answer_spec']['lure']['canonical'],'models_for_pair':'|'.join(p['models'])} for p in primary])
    rows=[];stages=[];alljobs={}
    for stage in ('baseline','attempt1','attempt1_controls','attempt2','attempt2_controls','attempt3','attempt3_controls'):
        jobs=data.read(OUT/stage/'jobs.json')['jobs'];rr=data.jsonl(OUT/stage/'responses.jsonl')
        assert len(rr)==len(jobs) and len({r['job_id'] for r in rr})==len(rr)
        alljobs.update({j['job_id']:j for j in jobs});rows.extend(dict(r,stage=stage) for r in rr)
        stages.append({'stage':stage,'requests':len(rr),'statuses':dict(collections.Counter(r['status'] for r in rr))})
    targetids={r['parent_world_id'] for r in data.read(OUT/'targets.json')['worlds']}
    ledger=[];trap_only=[]
    for wid,w in worlds.items():
        rr=[r for r in rows if r['parent_scenario_id']==wid and r['role']=='trap']
        attempts=sorted({alljobs[r['job_id']]['case']['additional_attempt'] for r in rr})
        assert len(attempts)<=3
        hits=[r for r in rr if data.valid_response(r) and r['grade']['outcome']=='lure']
        status='observed_before_additional_run' if wid in oldids else ('new_observation_after_additional_rewrite' if wid in byworld else ('trap_only_control_unconfirmed' if hits else 'no_observation_after_three_additional_attempts'))
        if wid in targetids:assert attempts==list(range(1,max(attempts)+1))
        if hits and wid not in byworld:trap_only.extend(hits)
        ledger.append({'parent_world_id':wid,'family':w['family'],'status':status,'observed_paired':wid in byworld,
            'matched_control_observed':byworld[wid]['matched_information_control'] if wid in byworld else False,
            'additional_attempt_count':len(attempts),'additional_trap_calls':len(rr),'additional_valid_lure_responses':len(hits),
            'evidence_level':byworld[wid]['evidence_level'] if wid in byworld else '',
            'observed_models':'|'.join(sorted({m for v in variants if v['parent_world_id']==wid for m in v['models']}))})
    csv_write(OUT/'all_175_status.csv',ledger);data.dump(OUT/'all_175_status.json',{'worlds':ledger})
    data.dump(RELEASE/'all_175_membership.json',ledger)
    remaining=[r for r in ledger if not r['observed_paired']]
    data.dump(OUT/'remaining_unobserved.json',{'worlds':remaining,'n':len(remaining),'not_proof_of_robustness':True})
    data.dump(OUT/'trap_only_observations.json',{'responses':trap_only,'not_in_paired_dataset':True})
    for name in ('run_plan.json','pre_trap_amendment.json'):
        for p,h in data.read(OUT/name)['sources'].items():assert data.sha(ROOT/p)==h,p
    assert all(r.get('off_evidence',{}).get('reasoning_tokens')==0 for r in rows if r.get('generation_id'))
    newids=set(byworld)-oldids
    summary=dict(info,initial_observed_worlds=111,new_observed_worlds=len(newids),
        attempts_current_run=len(rows),returned_model_responses=sum(bool(r.get('generation_id')) for r in rows),
        rounds=[data.read(OUT/f'attempt{n}_readout.json') for n in (1,2,3)],stages=stages,
        by_model_observed_worlds={m:len({p['parent_world_id'] for p in variants if m in p['models']}) for m in data.MODELS},
        new_worlds_by_type=dict(collections.Counter(worlds[w]['family'] for w in newids)),
        new_observed_world_ids=sorted(newids),n_trap_only_unpaired_worlds=len({r['parent_scenario_id'] for r in trap_only}),
        known_usage_cost_USD=sum(r.get('usage',{}).get('cost',0) for r in rows),
        every_remaining_world_received_up_to_three_new_candidates=True,observation_count_is_not_repeated_stability=True)
    data.dump(OUT/'summary.json',summary);data.dump(RELEASE/'summary.json',summary)
    taxonomy=data.read(RELEASE/'taxonomy.json')['types']
    csv_write(RELEASE/'type_counts.csv',[{'family':t['family'],'name_ko':t['name_ko'],'original_worlds':t['n_base_situations'],
        'previous_observed':sum(p['family']==t['family'] for p in oldprimary),
        'new_observed':sum(worlds[w]['family']==t['family'] for w in newids),
        'final_observed':sum(p['family']==t['family'] for p in primary),
        'remaining':sum(r['family']==t['family'] for r in remaining)} for t in taxonomy])
    html=(RELEASE/'examples.html').read_text(encoding='utf-8').replace('Observed v1','Observed v1.1').replace('Frontier-Observed v1','Frontier-Observed v1.1')
    (RELEASE/'examples.html').write_text(html,encoding='utf-8')
    text=[ '# CT-OR Frontier-Observed v1.1','',
        f'기존 v1의 111상황을 보존하고, 남은64상황에 최대3개 새 표현을 순차 시험해 {len(newids)}상황을 추가했다. 최종 {len(primary)}상황·{len(core["cases"])}입력·12유형이다.',
        f'동일 정보·질문의 대응 대조 정답까지 관찰된 상황은 {info["n_matched_control_worlds"]}개, 원대조군 기준 탐색 관찰은 {info["n_source_control_only_worlds"]}개다. 나머지 {len(remaining)}상황은 별도 목록에 보존했다.',
        '상황마다 새 표현은 최대3개다. 동일 표현을 여러 모델에 넣은 호출 수를 표현 시도 수나 독립 상황 수로 세지 않는다. 함정답 관찰로 포함된 뒤에는 새 표현을 시험하지 않았다.',
        'Terra·Luna는 OpenAI standard, DeepSeek V4 Pro0813은 Nebius FP8, reasoning OFF로 실행했다. 제공 경로는 관찰쌍 내에서 혼합하지 않았다. 샘플링은 제공자 기본값이며 결정론적 실행을 주장하지 않는다.',
        '한 번의 관찰을 포함 기준으로 삼았으며 반복 재현성이나 문장 구조의 인과적 증명을 뜻하지 않는다. 적응적 탐색 집합이므로 일반적인 실패율을 추정하는 평가 집합으로 쓰지 않는다.',
        'original oracle·gold·designated lure 및 사실 문장을 보존했다. 추가 요약은 원 사실에서 성립하는 정보다. 독립 사람 검증은 수행하지 않았다.',
        'en/core.json은 정답·oracle이 포함된 연구 데이터다. 모델 입력에는 question만 전달한다. 정답을 뺀 입력 목록은 en/public_inputs.jsonl이다.',
        'primary_pairs.csv는 상황당 대표 C/T쌍, observed_variants.json은 모든 관찰 표현, observation_evidence.json은 실제 응답과 generation ID, examples.html은 문항 탐색기다.',
        'all_175_membership.json에는 전체 원본 상황의 상태가 있다. 실험의 all_175_status.csv에는 추가 시도 수, 함정 응답 수가 있다. 대응 대조를 확인하지 못한 trap-only 관찰은 paired 데이터에 넣지 않는다.',
        '원본 CT-OR v3, v1 sealed 데이터·실험·ZIP은 변경하지 않았다. 현재 포인터는 experiments/datasets/ct_or_frontier_observed_current.json이다.',
        '이번 새 실행 근거는 results/cognitive_traps_remaining_search_20261108, 이전 근거는 results/cognitive_traps_observed_expansion_20261108 및 그 안에서 참조한 과거 실행에 있다.' ]
    (RELEASE/'README.md').write_text('\n\n'.join(text)+'\n',encoding='utf-8')
    manifest={p.relative_to(RELEASE).as_posix():{'sha256':data.sha(p),'bytes':p.stat().st_size} for p in RELEASE.rglob('*') if p.is_file() and p.name!='manifest.json'}
    data.dump(RELEASE/'manifest.json',manifest)
    data.dump(OUT/'audit.json',{'status':'PASS','all_positive_observations_verified_against_exact_source_prompt_and_generation':True,
        'every_original_primary_pair_preserved':True,'maximum_additional_candidates_per_world':3,'no_original_dataset_or_sealed_release_overwritten':True})
    packages={}
    sets=[('dataset',ROOT/'results/CT_OR_Frontier_Observed_v1_1_20261108.zip',{p.relative_to(RELEASE).as_posix():p for p in RELEASE.rglob('*') if p.is_file()})]
    members={'results/'+p.relative_to(OUT).as_posix():p for p in OUT.rglob('*') if p.is_file()}
    for n in set(data.read(OUT/'run_plan.json')['sources'])|set(data.read(OUT/'pre_trap_amendment.json')['sources'])|{Path(__file__).relative_to(ROOT).as_posix(),'tests/test_ct_or_remaining_search_20261108.py'}:
        members['source/'+n]=ROOT/n
    for p in RELEASE.rglob('*'):
        if p.is_file():members['release/'+p.relative_to(RELEASE).as_posix()]=p
    for p in (ROOT/'_workspace/cognitive_traps_remaining_search_20261108').glob('*.json'):members['model_metadata/'+p.name]=p
    sets.append(('experiment',ROOT/'results/cognitive_traps_remaining_search_20261108.zip',members))
    for name,path,members in sets:
        assert not path.exists()
        hashes={n:{'sha256':data.sha(p),'bytes':p.stat().st_size} for n,p in members.items()}
        with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED) as z:
            for n,p in members.items():z.write(p,n)
            z.writestr('PACKAGE_MANIFEST.json',json.dumps(hashes,indent=2))
        with zipfile.ZipFile(path) as z:
            for n,h in hashes.items():assert hashlib.sha256(z.read(n)).hexdigest()==h['sha256']
        packages[name]={'path':str(path),'sha256':data.sha(path),'bytes':path.stat().st_size}
    data.dump(OUT/'delivery_manifest.json',{'status':'complete','packages':packages,'dataset_summary':summary})
    pointer={'dataset_id':info['dataset_id'],'version':'1.1.0','dataset_path':(RELEASE/'en/core.json').relative_to(ROOT).as_posix(),
        'dataset_sha256':data.sha(RELEASE/'en/core.json'),'manifest_sha256':data.sha(RELEASE/'manifest.json'),
        'n_worlds':len(primary),'n_inputs':len(core['cases']),'parent_pool_worlds':175,'original_pool_pointer':'experiments/datasets/ct_or_current.json',
        'inclusion':'observed_once_with_correct_control; evidence tier retained','previous_version_pointer_snapshot':(OUT/'previous_dataset_pointer.json').relative_to(ROOT).as_posix()}
    data.dump(ROOT/'experiments/datasets/ct_or_frontier_observed_current.json',pointer)
    data.dump(ROOT/'experiments/ct_or_frontier_current.json',{'protocol_id':data.read(OUT/'run_plan.json')['protocol_id'],
        'plan_path':(OUT/'run_plan.json').relative_to(ROOT).as_posix(),'plan_sha256':data.sha(OUT/'run_plan.json'),
        'amendment_path':(OUT/'pre_trap_amendment.json').relative_to(ROOT).as_posix(),'amendment_sha256':data.sha(OUT/'pre_trap_amendment.json'),
        'active_exact_model_ids':list(data.MODELS),'mode':'reasoning_OFF_only','primary_metric':'observed_once_with_correct_control_and_designated_lure',
        'active_dataset_pointer':'experiments/datasets/ct_or_frontier_observed_current.json','dataset_screening_status':'completed_three_additional_attempts_sealed',
        'observed_worlds':len(primary),'original_world_pool':175,'remaining_unobserved_worlds':len(remaining),
        'results_summary_path':(OUT/'summary.json').relative_to(ROOT).as_posix(),'results_summary_sha256':data.sha(OUT/'summary.json'),
        'original_v3_and_observed_v1_preserved':True})
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
