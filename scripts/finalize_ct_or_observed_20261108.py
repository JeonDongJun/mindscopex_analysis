"""Seal a single observed-once release and a complete175world search ledger."""
import collections
import copy
import csv
import hashlib
import json
from pathlib import Path
import zipfile
from scripts import ct_or_observed_dataset_20261108 as data
from scripts import ct_or_observed_stages_v2_20261108 as stages

ROOT=data.ROOT;OUT=data.RUN;RELEASE=data.DATA/'release'


def csv_write(p,rows):
    if not rows:return
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        keys=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


def source_index():
    result={}
    for root in (data.OLD,data.ALT,OUT):
        jobs={};responses={}
        for p in root.glob('*/jobs.json'):
            for j in data.read(p)['jobs']:jobs[j['job_id']]=j
        for p in root.glob('*/responses.jsonl'):
            for r in data.jsonl(p):responses[r['job_id']]=r
        result[root.relative_to(ROOT).as_posix()]=(jobs,responses)
    return result


def main():
    assert data.read(OUT/'search_complete.json')['complete']
    assert not (OUT/'delivery_manifest.json').exists(), 'Never overwrite a sealed dataset release'
    assert not (ROOT/'results/CT_OR_Frontier_Observed_v1_20261108.zip').exists()
    pairs=stages.collected();initial=data.read(OUT/'initial_pair_observations.json')['pairs']
    info=data.publish(pairs,RELEASE,'sealed');variants,primary=data.aggregate(pairs);worlds=data.original_worlds()
    indexes=source_index();reviewed=[];flat_evidence=[]
    def actual(proof):
        normalized=proof['source'].replace('\\','/')
        base=next(k for k in indexes if normalized==k or normalized.startswith(k+'/'))
        jobs,rows=indexes[base];case=jobs[proof['job_id']]['case'];r=rows[proof['job_id']]
        assert r['generation_id']==proof['generation_id'] and r['model']==proof['model'] and r['provider']==proof['provider']
        assert data.textsha(r['response'])==proof['response_sha256'] and data.valid_response(r)
        return case
    for p in variants:
        for ob in p['observations']:
            c=actual(ob['control']);t=actual(ob['trap'])
            assert c['question']==p['control_question'] and t['question']==p['trap_question']
            assert c['oracle']==t['oracle']==worlds[p['parent_world_id']]['oracle']
            assert c['answer_spec']==t['answer_spec']==worlds[p['parent_world_id']]['answer_spec']
            assert ob['control']['model']==ob['trap']['model'] and ob['control']['provider']==ob['trap']['provider']
            if ob['matched_information_control']:assert c['query']==t['query'] and c['atomic_facts']==t['atomic_facts']
            for role in ('control','trap'):
                flat_evidence.append(dict(ob[role],parent_world_id=p['parent_world_id'],variant_id=p['variant_id'],role=role,
                                          matched_information_control=ob['matched_information_control']))
        p['control_query']=c['query'];p['control_atomic_facts']=c['atomic_facts']
        p['trap_query']=t['query'];p['entailed_addition']=t.get('entailed_addition')
        p['rewrite_description']=t.get('rewrite_description',t.get('semantic_review','Historical preserved expression'))
    by_variant={(p['parent_world_id'],data.textsha(p['control_question']),data.textsha(p['trap_question'])):p for p in variants}
    by_world=collections.defaultdict(list)
    for p in variants:by_world[p['parent_world_id']].append(p)
    primary=[by_variant[(p['parent_world_id'],data.textsha(p['control_question']),data.textsha(p['trap_question']))] for p in primary]
    core=data.read(RELEASE/'en/core.json');pp={p['parent_world_id']:p for p in primary}
    for c in core['cases']:
        p=pp[c['parent_world_id']];c['scenario_id']=c['parent_world_id']
        c['all_observed_models_for_world']=sorted({m for v in by_world[c['parent_world_id']] for m in v['models']})
        c['entailed_addition']=p.get('entailed_addition')
        if c['role']=='control':
            c['query']=p['control_query'];c['atomic_facts']=p['control_atomic_facts']
        c['paired_query_has_same_logical_target']=True
    data.dump(RELEASE/'en/core.json',core);data.dump(RELEASE/'observed_variants.json',{'variants':variants})
    with (RELEASE/'en/public_inputs.jsonl').open('w',encoding='utf-8') as f:
        for c in core['cases']:f.write(json.dumps({k:c[k] for k in ('case_id','scenario_id','family','role','question')},ensure_ascii=False)+'\n')
    csv_write(RELEASE/'primary_pairs.csv',[{'parent_world_id':p['parent_world_id'],'family':p['family'],'evidence_level':p['evidence_level'],
        'control_question':p['control_question'],'trap_question':p['trap_question'],'gold':p['answer_spec']['gold']['canonical'],
        'designated_lure':p['answer_spec']['lure']['canonical'],'models_for_this_pair':'|'.join(p['models']),
        'all_observed_models_for_world':'|'.join(sorted({m for v in by_world[p['parent_world_id']] for m in v['models']})),
        'positive_observation_links':p['n_positive_observations']} for p in primary])
    data.dump(RELEASE/'observation_evidence.json',{'note':'Observation links are not independent samples. Exact generation IDs and model/provider are retained.','rows':flat_evidence})
    initial_ids={p['parent_world_id'] for p in initial};observed=set(pp)
    plan=data.read(OUT/'run_plan.json')
    for n,h in plan['sources'].items():assert data.sha(ROOT/n)==h,n
    baseline={(r['model'],r['parent_scenario_id']):r for r in data.jsonl(OUT/'baseline/responses.jsonl')}
    new_rows=[];jobs={};stage_records=[]
    for stage in ('baseline','round1','round1_controls','round2','round2_controls','round3','round3_controls'):
        jj={j['job_id']:j for j in data.read(OUT/stage/'jobs.json')['jobs']};rr=data.jsonl(OUT/stage/'responses.jsonl')
        assert len(rr)==len(jj) and len({r['job_id'] for r in rr})==len(rr)
        jobs.update(jj)
        for r in rr:new_rows.append(dict(r,stage=stage))
        stage_records.append({'stage':stage,'requests':len(rr),'expected':len(jj),'statuses':dict(collections.Counter(r['status'] for r in rr))})
    allstatus=[]
    for wid,w in worlds.items():
        rr=[r for r in new_rows if r['parent_scenario_id']==wid];tr=[r for r in rr if r['role']=='trap']
        eligible=[m for m in data.MODELS if baseline[(m,wid)]['grade']['outcome']=='correct']
        state='observed_before_this_run' if wid in initial_ids else ('new_observation_after_rewrite' if wid in observed else ('no_qualified_baseline_model' if not eligible else 'no_observation_in_tested_rewrites'))
        allstatus.append({'parent_world_id':wid,'family':w['family'],'status':state,'observed':wid in observed,
             'matched_control_observed':pp[wid]['matched_information_control'] if wid in pp else False,
             'new_trap_calls':len(tr),'new_lure_responses':sum(r['grade']['outcome']=='lure' for r in tr),
             'new_other_errors':sum(r['grade']['outcome']=='other_incorrect' for r in tr),
             'new_unresolved':sum(r['grade']['outcome']=='manual_review' for r in tr),'eligible_models_today':'|'.join(eligible),
             'all_observed_models':'|'.join(sorted({m for v in by_world[wid] for m in v['models']})) if wid in observed else ''})
    csv_write(OUT/'all_175_status.csv',allstatus);data.dump(OUT/'all_175_status.json',{'worlds':allstatus})
    data.dump(RELEASE/'all_175_membership.json',allstatus)
    remaining=[s for s in allstatus if not s['observed']];data.dump(OUT/'remaining_unobserved.json',{'worlds':remaining,'n':len(remaining),'not_proof_of_robustness':True})
    taxonomy=data.read(RELEASE/'taxonomy.json')['types'];type_rows=[]
    for t in taxonomy:
        f=t['family'];obs=[s for s in allstatus if s['family']==f and s['observed']]
        type_rows.append({'family':f,'name_ko':t['name_ko'],'original_worlds':t['n_base_situations'],
             'initial_observed':sum(p['family']==f for p in data.aggregate(initial)[1]),'final_observed':len(obs),
             'new_observed':sum(s['status']=='new_observation_after_rewrite' for s in obs),
             'matched_control_observed':sum(s['matched_control_observed'] for s in obs),
             'source_control_only_observed':sum(not s['matched_control_observed'] for s in obs),
             'remaining':t['n_base_situations']-len(obs)})
    csv_write(RELEASE/'type_counts.csv',type_rows)
    model_counts={m:len({p['parent_world_id'] for p in variants if m in p['models']}) for m in data.MODELS}
    modes=[r for r in new_rows if r.get('generation_id')]
    assert all(r['off_evidence']['reasoning_tokens']==0 and not r['off_evidence']['trace_fields'] for r in modes)
    summary=dict(info,initial_observed_worlds=len(initial_ids),new_observed_worlds=len(observed-initial_ids),
        attempts_current_run=len(new_rows),returned_model_responses=len(modes),reported_reasoning0_responses=len(modes),
        by_model_observed_worlds=model_counts,rounds=[data.read(OUT/f'round{i}_readout.json') for i in (1,2,3)],
        stages=stage_records,unobserved_status_counts=dict(collections.Counter(s['status'] for s in remaining)),
        known_usage_cost_USD=sum(r.get('usage',{}).get('cost',0) for r in new_rows),
        observation_count_is_not_repeated_stability=True)
    data.dump(RELEASE/'summary.json',summary);data.dump(OUT/'summary.json',summary)
    # A single primary C/T pair perworld; exact extra variants remain nested.
    readme=['# CT-OR Frontier-Observed v1','',f'기존 CT-OR v3의175상황에서 1회 이상 대조 정답·지정 함정답이 관찰된 {len(observed)}상황을 선별했다. 유형은12개를 유지하며 기본 입력은 대조1·함정1의 {len(core["cases"])}개다. 추가표현을독립상황으로늘려세지않는다.','',
        f'이전기록에서76상황을추출했고,미관찰99상황을최대3차례수정·테스트해{len(observed-initial_ids)}상황을추가했다. 아직관찰되지않은{len(remaining)}상황은포함하지않았고실행결과의remaining_unobserved.json에보존했다.','',
        f'정확히같은정보·질문을사용한대응대조정답도관찰된상황은{info["n_matched_control_worlds"]}개다. 나머지{info["n_source_control_only_worlds"]}개는원래대조군정답과실제함정답에근거한탐색관찰이다. matched_information_control과evidence_level로구분한다. 대응대조확인이없거나실패한경우를같은수준의쌍TSP로확정하지않는다. 사용자의1회관찰포함기준에따라두근거수준을한버전안에함께보존했다.','',
        '한번관찰은매번재현되거나문장구조가원인이라는뜻이아니다. 세모델모두적응적탐색대상이며새집합의함정률은모집단실패율이아니다. 영어질문은정답·사실·질문대상을유지하며재작성했고프로그램검사와assistant언어검토를수행했으나독립사람검증은아니다.','',
        'Terra·Luna는OpenAI경로,이번수정의DeepSeek V4 Pro0813은Nebius FP8경로를사용했다. 과거관찰에는DeepInfra FP8도있으며같은관찰쌍에서모델·공급경로를섞지않았다. API보고reasoning0·추론필드없음·유효한완료응답만포함근거로썼고오류·잘림·미판정·지정하지않은다른오답은근거에서제외했다.','',
        '- en/core.json: 주평가입력. 정답·oracle은메타데이터이며모델입력에함께넣지않는다.','- en/public_inputs.jsonl: 정답없는입력목록. 실제API에는question만전달한다.','- primary_pairs.csv: 상황당한쌍의정확한대조·실패문장.','- observed_variants.json: 추가관찰표현과모든성공근거.','- observation_evidence.json: 실제모델·공급경로·generation ID·응답·출처.','- all_175_membership.json: 원래175상황전체의선별/미선별상태.','- type_counts.csv: 유형별원본수·추출수·추가성공수·남은수.','- examples.html: 실제문항과관찰응답탐색기.','',
        '모든옛sealed데이터·실험은유지했다. 새선별판의참조포인터는experiments/datasets/ct_or_frontier_observed_current.json이며,ct_or_current.json은원본175상황풀인v3를가리킨다.']
    (RELEASE/'README.md').write_text('\n'.join(readme)+'\n',encoding='utf-8')
    manifest={p.relative_to(RELEASE).as_posix():{'sha256':data.sha(p),'bytes':p.stat().st_size} for p in RELEASE.rglob('*') if p.is_file() and p.name!='manifest.json'}
    data.dump(RELEASE/'manifest.json',manifest)
    pointer={'dataset_id':summary['dataset_id'],'version':'1.0.0','dataset_path':(RELEASE/'en/core.json').relative_to(ROOT).as_posix(),
         'dataset_sha256':data.sha(RELEASE/'en/core.json'),'manifest_sha256':data.sha(RELEASE/'manifest.json'),
         'n_worlds':len(observed),'n_inputs':len(core['cases']),'parent_pool_worlds':175,
         'original_pool_pointer':'experiments/datasets/ct_or_current.json','inclusion':'observed_once_with_correct_control; evidence tier retained'}
    data.dump(ROOT/'experiments/datasets/ct_or_frontier_observed_current.json',pointer)
    data.dump(OUT/'audit.json',{'status':'PASS','every_retained_observation_verified_against_source_generation_and_exact_prompt':True,
         'provider_and_model_never_mixed_within_observation':True,'original_facts_oracle_gold_lure_unchanged':True,
         'source_control_metadata_preserves_actual_original_query_and_facts':True,'one_primary_pair_per_parent_world':True,
         'all_frozen_executor_sources_unchanged':True,'primary_inputs':len(core['cases']),'worlds':len(observed),
         'no_unobserved_worlds_fabricated_as_success':True})
    # Dataset-only archive plus a separate full execution/provenance archive.
    packages={}
    targets=[('dataset',ROOT/'results/CT_OR_Frontier_Observed_v1_20261108.zip',
              {p.relative_to(RELEASE).as_posix():p for p in RELEASE.rglob('*') if p.is_file()})]
    members={'results/'+p.relative_to(OUT).as_posix():p for p in OUT.rglob('*') if p.is_file() and p.name!='delivery_manifest.json'}
    for name in ('ct_or_observed_dataset_20261108.py','ct_or_observed_runner_20261108.py','ct_or_observed_variants_20261108.py','ct_or_observed_stages_20261108.py','ct_or_observed_stages_v2_20261108.py','ct_or_observed_pipeline_20261108.py',Path(__file__).name):members['source/scripts/'+name]=ROOT/'scripts'/name
    for n in plan['sources']:members['source/'+n]=ROOT/n
    for name in ('ct_or_frontier_variant_factory_20261107.py','prepare_cognitive_traps_frontier_structure_20261107.py'):members['source/scripts/'+name]=ROOT/'scripts'/name
    members['source/tests/test_ct_or_observed_curation_20261108.py']=ROOT/'tests/test_ct_or_observed_curation_20261108.py'
    for p in (data.DATA/'initial_snapshot').rglob('*'):
        if p.is_file():members['initial_frozen_extraction/'+p.relative_to(data.DATA/'initial_snapshot').as_posix()]=p
    for p in RELEASE.rglob('*'):
        if p.is_file():members['release/'+p.relative_to(RELEASE).as_posix()]=p
    for p in (ROOT/'_workspace/cognitive_traps_observed_expansion_20261108').glob('*.json'):members['model_metadata/'+p.name]=p
    targets.append(('experiment',ROOT/'results/cognitive_traps_observed_expansion_20261108.zip',members))
    for name,path,members in targets:
        assert not path.exists();hashes={n:{'sha256':data.sha(p),'bytes':p.stat().st_size} for n,p in members.items()}
        with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED) as z:
            for n,p in members.items():z.write(p,n)
            z.writestr('PACKAGE_MANIFEST.json',json.dumps(hashes,indent=2))
        with zipfile.ZipFile(path) as z:
            for n,r in hashes.items():assert hashlib.sha256(z.read(n)).hexdigest()==r['sha256']
        packages[name]={'path':str(path),'sha256':data.sha(path),'bytes':path.stat().st_size,'verified_members':len(hashes)}
    data.dump(OUT/'delivery_manifest.json',{'status':'complete','packages':packages,'dataset_summary':summary})
    print(json.dumps(data.read(OUT/'delivery_manifest.json'),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
