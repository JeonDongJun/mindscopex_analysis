"""Complete one-hit view, including explicitly unconfirmed-control observations.

The sealed paired-only view is retained. Its one excluded trap observation is
included here as a trap-only situation, with no invented successful control.
"""
import collections
import copy
import hashlib
import html
import json
from pathlib import Path
import shutil
import zipfile
from scripts import ct_or_remaining_search_20261108 as s
from scripts.finalize_ct_or_remaining_20261108 import csv_write

d=s.data;ROOT=d.ROOT;OUT=s.OUT
PAIRED=s.ASSETS/'release';FULL=s.ASSETS/'complete_release'


def main():
    assert not FULL.exists(),'Do not overwrite complete release'
    for name,p in d.read(OUT/'delivery_manifest.json')['packages'].items():assert d.sha(p['path'])==p['sha256']
    shutil.copytree(PAIRED,FULL)
    core=d.read(FULL/'en/core.json');summary=d.read(PAIRED/'summary.json')
    byworld={c['parent_world_id']:c for c in core['cases'] if c['role']=='trap'}
    rows=d.read(OUT/'trap_only_observations.json')['responses']
    jobs={j['job_id']:j for p in OUT.glob('*/jobs.json') for j in d.read(p)['jobs']}
    allresponses=[r for p in OUT.glob('*/responses.jsonl') for r in d.jsonl(p)]
    additional=[];v=d.read(FULL/'observed_variants.json');e=d.read(FULL/'observation_evidence.json')
    for row in rows:
        assert d.valid_response(row) and row['grade']['outcome']=='lure'
        wid=row['parent_scenario_id'];assert wid not in byworld
        c=copy.deepcopy(jobs[row['job_id']]['case']);controls=[r for r in allresponses if r['parent_scenario_id']==wid and r['model']==row['model'] and r['role'] in ('baseline','matched_control')]
        assert not any(d.valid_response(r) and r['grade']['outcome']=='correct' for r in controls)
        proof=d.evidence_row(row,'lure',OUT.relative_to(ROOT).as_posix())
        c.update(scenario_id=wid,role='trap',dataset_id='CT-OR-Frontier-Observed-v1.1',
            evidence_level='trap_observed_control_unconfirmed',matched_information_control=False,
            correct_control_confirmed=False,models=[row['model']],all_observed_models_for_world=[row['model']],
            n_positive_observations=1,observation_references=[{'trap':proof,'control':None,'matched_information_control':False}],
            diagnostic_control_responses=[{'role':r['role'],'response':r.get('response',''),'grade':r['grade'],'job_id':r['job_id']} for r in controls])
        core['cases'].append(c);additional.append(c);byworld[wid]=c
        e['rows'].append(dict(proof,parent_world_id=wid,variant_id=c['variant_id'],role='trap',matched_information_control=False,correct_control_confirmed=False))
        v['variants'].append({'parent_world_id':wid,'family':c['family'],'trap_question':c['question'],'control_question':None,
            'oracle':c['oracle'],'answer_spec':c['answer_spec'],'variant_id':c['variant_id'],'models':[row['model']],
            'evidence_level':c['evidence_level'],'correct_control_confirmed':False,'matched_information_control':False,
            'observations':c['observation_references'],'diagnostic_control_responses':c['diagnostic_control_responses']})
    for c in core['cases']:
        c.setdefault('correct_control_confirmed',True)
    ledger=d.read(OUT/'all_175_status.json')['worlds']
    for r in ledger:
        r['observed_once']=r['observed_paired'] or r['status']=='trap_only_control_unconfirmed'
        if r['status']=='trap_only_control_unconfirmed':r['evidence_level']='trap_observed_control_unconfirmed'
    counts=collections.Counter(c['family'] for c in byworld.values());initial=111
    summary.update(n_observed_worlds=len(byworld),n_primary_inputs=len(core['cases']),n_observed_variants=len(v['variants']),
        n_paired_control_confirmed_worlds=len(byworld)-len(additional),n_control_unconfirmed_worlds=len(additional),
        n_remaining_worlds=175-len(byworld),by_type=dict(counts),new_observed_worlds=len(byworld)-initial,
        new_paired_control_confirmed_worlds=26,new_control_unconfirmed_worlds=len(additional),
        inclusion='At least one valid OFF designated-lure observation; evidence tiers distinguish matched correct control, original correct control, and unconfirmed control.',
        paired_evaluation_view_path=(PAIRED/'en/core.json').relative_to(ROOT).as_posix(),
        paired_evaluation_view_sha256=d.sha(PAIRED/'en/core.json'))
    summary['new_worlds_by_type']=dict(collections.Counter(c['family'] for c in byworld.values() if c['parent_world_id'] not in {p['parent_world_id'] for p in s.initial_pairs()}))
    for roundinfo in summary['rounds']:
        n=roundinfo['attempt'];extra=sum(c['additional_attempt']==n for c in additional)
        roundinfo['new_paired_worlds']=roundinfo['new_worlds'];roundinfo['new_control_unconfirmed_worlds']=extra
        roundinfo['new_worlds']+=extra;roundinfo['cumulative_observed_worlds']+=sum(c['additional_attempt']<=n for c in additional)
        roundinfo['remaining_worlds']=175-roundinfo['cumulative_observed_worlds']
    # The preceding paired-only summary remains sealed and is explicitly named.
    summary['paired_only_summary_path']=(OUT/'summary.json').relative_to(ROOT).as_posix()
    summary['n_trap_only_unpaired_worlds']=len(additional)
    summary['new_observed_world_ids']=sorted(set(summary['new_observed_world_ids'])|{c['parent_world_id'] for c in additional})
    for model in d.MODELS:summary['by_model_observed_worlds'][model]=len({c['parent_world_id'] for c in byworld.values() if model in c['all_observed_models_for_world']})
    core.update(summary)
    d.dump(FULL/'en/core.json',core);d.dump(FULL/'summary.json',summary);d.dump(OUT/'complete_summary.json',summary)
    d.dump(FULL/'observed_variants.json',v);d.dump(FULL/'observation_evidence.json',e)
    with (FULL/'en/public_inputs.jsonl').open('w',encoding='utf-8') as f:
        for c in core['cases']:f.write(json.dumps({k:c[k] for k in ('case_id','scenario_id','family','role','question')},ensure_ascii=False)+'\n')
    csv_write(OUT/'all_175_observation_status.csv',ledger);d.dump(FULL/'all_175_membership.json',ledger)
    d.dump(OUT/'strictly_unobserved.json',{'worlds':[r for r in ledger if not r['observed_once']],'n':sum(not r['observed_once'] for r in ledger)})
    d.dump(FULL/'control_unconfirmed_cases.json',{'cases':additional,'n':len(additional),'correct_control_not_claimed':True})
    tax=d.read(FULL/'taxonomy.json')
    for t in tax['types']:t['n_observed_worlds']=counts[t['family']]
    d.dump(FULL/'taxonomy.json',tax)
    csv_write(FULL/'type_counts.csv',[{'family':t['family'],'name_ko':t['name_ko'],'original_worlds':t['n_base_situations'],
        'final_observed_once':counts[t['family']],'new_observed_once':summary['new_worlds_by_type'].get(t['family'],0),
        'control_unconfirmed':sum(c['family']==t['family'] for c in additional),
        'remaining_unobserved':t['n_base_situations']-counts[t['family']]} for t in tax['types']])
    with (FULL/'primary_pairs.csv').open('a',encoding='utf-8',newline='') as f:
        import csv
        w=csv.writer(f)
        for c in additional:w.writerow([c['parent_world_id'],c['family'],c['evidence_level'],'',c['question'],c['answer_spec']['gold']['canonical'],c['answer_spec']['lure']['canonical'],'|'.join(c['models'])])
    page=(FULL/'examples.html').read_text(encoding='utf-8')
    page=page.replace(f'현재 137상황·274주 입력',f'현재 {len(byworld)}상황·{len(core["cases"])}주 입력')
    for c in additional:
        card='<details><summary>대조군 미확정 · '+html.escape(c['parent_world_id'])+'</summary><p>함정답은 관찰됐으나 대조군 정답은 확인되지 않은 상황입니다. paired 평가 집합에서는 제외합니다.</p><pre>'+html.escape(c['question'])+'</pre><p>정답: '+html.escape(c['answer_spec']['gold']['canonical'])+' · 관찰 응답: '+html.escape(c['observation_references'][0]['trap']['response'])+'</p></details>'
        page=page.replace('</html>',card+'</html>')
    page=page.replace('<h1>CT-OR Frontier-Observed v1.1</h1>','<h1>CT-OR Frontier-Observed v1.1</h1><p>1회 함정답 관찰 기준의 전체 138상황입니다. 대조군 확인 137상황과 미확정 1상황을 함께 보존하되 구분합니다.</p>')
    (FULL/'examples.html').write_text(page,encoding='utf-8')
    (FULL/'README.md').write_text('\n\n'.join(['# CT-OR Frontier-Observed v1.1 — 전체 1회 관찰판',
        '원본175상황 중 최소1회 지정 함정답이 관찰된 138상황·12유형을 포함한다. 기존111개에서 추가3차례 수정으로27개를 추가했다. 37개는 미관찰로 남겼다.',
        '근거 수준은 대응 대조 정답108상황, 원대조 정답29상황, 대조 정답 미확정1상황이다. 마지막1개는 함정답 관찰만으로 포함하며 TSP라고 확정하지 않는다.',
        '기본 입력은 대조·함정137쌍(274입력)과 대조 미확정1상황의 함정1개, 총275입력이다. 동일 상황의 추가표현이나 반복관찰을 독립상황으로 세지 않는다.',
        '대조군 확인137상황만 분석할 때는 summary.json의 paired_evaluation_view_path와 SHA를 사용하거나 correct_control_confirmed=true인 입력만 필터링한다. 1회 관찰 기준 전체는 en/core.json이다.',
        '실제 모델에는 question만 전달한다. en/public_inputs.jsonl에는 정답이 없다. oracle과 answer_spec은 모델에 제공하지 않는다.',
        'control_unconfirmed_cases.json에 대조 미확정 문항·함정 실제 응답·대조 진단 응답을 보존한다. 이 사례의 짧은 대조 응답은 수동 판정이 필요한 상태로 유지했다.',
        '세 번의 추가시도에서 새로 관찰한 상황은7·3·17개다. 함정답이 관찰되고 대조 근거가 확보된 상황은 후속 표현 시험을 중단했다. 남은37개는 세 표현을 모두 시험했다.',
        'Terra·Luna(OpenAI standard), DeepSeek V4 Pro0813(Nebius FP8), reasoning OFF. 모든685API응답이 돌아왔고 보고된 reasoning tokens는0이다. 잘림·모호 응답·지정하지 않은 오답을 함정 관찰로 세지 않았다.',
        '사실 문장·정답·oracle·지정 함정답 및 교환 순서를 보존하고, 참인 경쟁 정보와 범위·이중 부정·삽입 위치를 수정했다. 독립 사람 검증이나 문장 구조의 인과적 증명을 주장하지 않는다.',
        '기존 CT-OR v3와 v1, 새137쌍 전용 sealed view는 변경하지 않았다. 전체 실험 결과는 results/cognitive_traps_remaining_search_20261108/complete_summary.json이다. 1회 관찰은 반복 안정성이나 일반적인 실패율을 뜻하지 않는다.'])+'\n',encoding='utf-8')
    for name,p in d.read(OUT/'delivery_manifest.json')['packages'].items():assert d.sha(p['path'])==p['sha256']
    manifest={p.relative_to(FULL).as_posix():{'sha256':d.sha(p),'bytes':p.stat().st_size} for p in FULL.rglob('*') if p.is_file() and p.name!='manifest.json'}
    d.dump(FULL/'manifest.json',manifest)
    path=ROOT/'results/CT_OR_Frontier_Observed_v1_1_complete_20261108.zip';assert not path.exists()
    with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for p in FULL.rglob('*'):
            if p.is_file():z.write(p,p.relative_to(FULL).as_posix())
        z.write(Path(__file__),'source/'+Path(__file__).name)
        z.writestr('PACKAGE_MANIFEST.json',json.dumps(manifest,indent=2))
    with zipfile.ZipFile(path) as z:
        for n,r in manifest.items():assert hashlib.sha256(z.read(n)).hexdigest()==r['sha256']
    receipt={'status':'complete','full_dataset_zip':str(path),'sha256':d.sha(path),'dataset_summary':summary}
    d.dump(OUT/'complete_delivery_manifest.json',receipt)
    pointer=d.read(ROOT/'experiments/datasets/ct_or_frontier_observed_current.json')
    pointer.update(dataset_path=(FULL/'en/core.json').relative_to(ROOT).as_posix(),dataset_sha256=d.sha(FULL/'en/core.json'),
        manifest_sha256=d.sha(FULL/'manifest.json'),n_worlds=138,n_inputs=275,n_paired_control_confirmed_worlds=137,n_control_unconfirmed_worlds=1,
        paired_evaluation_view_path=summary['paired_evaluation_view_path'],paired_evaluation_view_sha256=summary['paired_evaluation_view_sha256'],
        inclusion='at_least_one_valid_designated_lure; three explicit control-evidence tiers')
    d.dump(ROOT/'experiments/datasets/ct_or_frontier_observed_current.json',pointer)
    pointer=d.read(ROOT/'experiments/ct_or_frontier_current.json')
    pointer.update(observed_worlds=138,paired_control_confirmed_worlds=137,control_unconfirmed_worlds=1,remaining_unobserved_worlds=37,
        primary_metric='observed_once_designated_lure_with_control_evidence_tiers',
        results_summary_path=(OUT/'complete_summary.json').relative_to(ROOT).as_posix(),results_summary_sha256=d.sha(OUT/'complete_summary.json'))
    d.dump(ROOT/'experiments/ct_or_frontier_current.json',pointer)
    print(json.dumps({'worlds':138,'paired':137,'unconfirmed':1,'new_worlds':27,'remaining':37,'inputs':275,'zip':str(path)},ensure_ascii=False))


if __name__=='__main__':main()
