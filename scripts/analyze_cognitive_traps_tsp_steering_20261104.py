"""Descriptive, world-paired steering readouts with explicit controls and no significance claims."""
from __future__ import annotations
import csv
import hashlib
import html
import json
from collections import Counter,defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RESULT=ROOT/'results/cognitive_traps_tsp_steering_20261104'
WORK=ROOT/'_workspace/cognitive_traps_tsp_steering_20261104'


def world_metrics(baseline,edited):
    """One semantic world, retaining both controls and the neutral trap replication."""
    assert set(baseline)==set(edited)
    controls=[r for r in baseline if r in ('control','source_control','matched_control')]
    traps=[r for r in baseline if r in ('trap','candidate','wrapper_replication')]
    assert controls and traps
    get=lambda rows,r:rows[r]['outcome']
    base_tsp=all(get(baseline,r)=='correct' for r in controls) and all(get(baseline,r)=='lure' for r in traps)
    control_correct=all(get(edited,r)=='correct' for r in controls)
    all_traps_correct=all(get(edited,r)=='correct' for r in traps)
    return {'baseline_TSP_reproduced':base_tsp,'strict_rescue':base_tsp and control_correct and all_traps_correct,
            'any_trap_correct_controls_preserved':base_tsp and control_correct and any(get(edited,r)=='correct' for r in traps),
            'both_traps_still_lure':all(get(edited,r)=='lure' for r in traps),
            'control_harm':any(get(baseline,r)=='correct' and get(edited,r)!='correct' for r in controls),
            'lure_escape_without_full_correct_rescue':all(get(edited,r)!='lure' for r in traps) and not(control_correct and all_traps_correct),
            'any_answer_tokens_changed':any(baseline[r]['generated_ids']!=edited[r]['generated_ids'] for r in baseline),
            'any_outcome_changed':any(get(baseline,r)!=get(edited,r) for r in baseline),
            'any_uncertain_or_truncated':any(get(edited,r) in ('manual_review','truncated') for r in edited),
            'n_controls':len(controls),'n_traps':len(traps)}


def load(p):return json.loads(p.read_text(encoding='utf-8'))
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def csv_write(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    completion=load(RESULT/'completion.json');assert completion['status']=='complete'
    out=RESULT/'report';out.mkdir(exist_ok=True)
    plan=load(WORK/'source/plan.json');cohorts=load(WORK/'source/cohorts.json')['models']
    choices=load(WORK/'source/features.json')['features']
    baseline={};interventions=[];model_summary={};worlds=[];coverage=[]
    for m in plan['model_order']:
        folder=RESULT/'runs'/m;done=load(folder/'completion.json')
        assert sha(folder/'baseline.jsonl')==done['baseline_sha256']
        assert sha(folder/'interventions.jsonl')==done['interventions_sha256']
        assert sha(folder/'baseline_states.npz')==done['states_sha256']
        base={r['case_id']:r for r in map(json.loads,(folder/'baseline.jsonl').read_text().splitlines())}
        rows=list(map(json.loads,(folder/'interventions.jsonl').read_text().splitlines()))
        assert len(rows)==done['n_intervention_rows'] and len({r['row_id'] for r in rows})==len(rows)
        assert len(base)==done['n_baseline_cases']
        baseline[m]=base;interventions+=rows
        group_rows=defaultdict(dict)
        for r in rows:
            group_rows[(r['dataset'],r['scenario_id'],r['feature_namespace'],r['arm'])][r['role']]=r
            if r['arm']=='identity':assert r['generated_ids']==base[r['case_id']]['generated_ids']
        reproduced=Counter();eligible=Counter();skipped=Counter()
        for group in cohorts[m]:
            bb={c['intervention_role']:base[c['case_id']] for c in group['cases']}
            result=world_metrics(bb,bb);reproduced[group['dataset']]+=result['baseline_TSP_reproduced']
            selected=[f for f in choices if f['model_key']==m and f['family']==group['family']]
            eligible[group['dataset']]+=bool(selected)
            if not selected:skipped[group['family']]+=1
            coverage.append({'model':m,'dataset':group['dataset'],'scenario_id':group['scenario_id'],'family':group['family'],
                'baseline_TSP_reproduced':result['baseline_TSP_reproduced'],'n_selected_features':len(selected),
                'selected_K':','.join(str(f['top_k']) for f in selected)})
            for f in selected:
                for arm in plan['arms']:
                    if arm=='baseline':continue
                    ee=group_rows[(group['dataset'],group['scenario_id'],f['feature_namespace'],arm)]
                    assert len(ee)==len(bb)
                    metric=world_metrics(bb,ee)
                    worlds.append({'model':m,'dataset':group['dataset'],'scenario_id':group['scenario_id'],'family':group['family'],
                        'top_k':f['top_k'],'layer':f['layer'],'feature_id':f['feature_id'],'feature_namespace':f['feature_namespace'],
                        'arm':arm,**metric})
        model_summary[m]={'n_original_cohort_worlds':len(cohorts[m]),'n_baseline_cases':len(base),
            'n_intervention_generations':len(rows),'new_baseline_TSP_reproduced':dict(reproduced),
            'worlds_with_a_selected_feature':dict(eligible),'skipped_families_no_primary_qualified_feature':dict(skipped),
            'baseline_token_reproduction_cases':sum(r['same_tokens_as_previous'] for r in base.values()),
            'n_identity_checks':sum(r['arm']=='identity' for r in rows)}
    aggregate=[]
    for m in plan['model_order']:
        for dataset in ('core360','rewrite175_strict'):
            for k in (50,100):
                for arm in plan['arms']:
                    if arm in ('baseline','identity'):continue
                    subset=[w for w in worlds if w['model']==m and w['dataset']==dataset and w['top_k']==k and w['arm']==arm]
                    if not subset:continue
                    rr=[w for w in subset if w['baseline_TSP_reproduced']]
                    row={'model':m,'dataset':dataset,'top_k':k,'arm':arm,'n_original_eligible_worlds':len(subset),'n_reproduced_TSP_worlds':len(rr)}
                    for field in ('strict_rescue','any_trap_correct_controls_preserved','control_harm','both_traps_still_lure',
                                  'lure_escape_without_full_correct_rescue','any_answer_tokens_changed','any_outcome_changed','any_uncertain_or_truncated'):
                        row[field]=sum(w[field] for w in rr)
                    row['strict_rescue_all_original_worlds']=sum(w['strict_rescue'] for w in subset)
                    aggregate.append(row)
    manipulation=[]
    for f in choices:
        for arm in plan['arms']:
            if arm in ('baseline','identity'):continue
            rows=[r for r in interventions if r['feature_namespace']==f['feature_namespace'] and r['arm']==arm]
            positive=[r for r in rows if r['diagnostics']['pre_coefficient']>0]
            manipulation.append({'model':f['model_key'],'family':f['family'],'top_k':f['top_k'],'layer':f['layer'],
                'feature_id':f['feature_id'],'arm':arm,'n_cases':len(rows),'n_active_before':len(positive),
                'n_nonzero_effective_edits':sum(r['diagnostics']['effective_delta_norm']>0 for r in rows),
                'n_coefficient_decreased':sum(r['diagnostics']['post_coefficient']<r['diagnostics']['pre_coefficient'] for r in rows),
                'n_coefficient_increased':sum(r['diagnostics']['post_coefficient']>r['diagnostics']['pre_coefficient'] for r in rows),
                'mean_relative_effective_delta_norm':sum(r['diagnostics']['relative_effective_delta_norm'] for r in rows)/len(rows)})
    summary={'status':'complete','name':'Trap-Sensitive Pair (TSP) feature steering','models':model_summary,
        'n_new_generations':sum(x['n_baseline_cases']+x['n_intervention_generations'] for x in model_summary.values()),
        'n_selected_features':len(choices),'n_baseline_cases':sum(len(b) for b in baseline.values()),
        'n_intervention_generations':len(interventions),'n_identity_checks':sum(x['n_identity_checks'] for x in model_summary.values()),
        'all_identity_checks_passed':True,'primary_arms':['remove','add_reference'],'random_directions_per_arm':3,
        'unit':'scenario_id within each model/dataset/K. Seeds/roles/SAE variants are not independent new situations.',
        'primary_denominator':'New-baseline-reproduced TSP worlds with an available previously qualified type feature. Original full cohort coverage also retained.',
        'strict_rescue':'All trap versions correct AND all matched controls remain correct.',
        'scope':'Descriptive exploratory interventions on response-selected cohorts. No confirmatory p-values or unseen-template causal generalization.',
        'steering_site':plan['hook'],'summary_rows':aggregate}
    dump(out/'summary.json',summary);dump(out/'world_results.json',{'worlds':worlds})
    csv_write(out/'aggregate.csv',aggregate);csv_write(out/'world_results.csv',worlds)
    csv_write(out/'cohort_coverage.csv',coverage);csv_write(out/'manipulation_checks.csv',manipulation)
    payload={'summary':summary,'dataset_summary':load(RESULT/'dataset_and_TSP_summary.json'),
        'features':choices,'cohorts':cohorts,'baseline':baseline,'rows':interventions,'world_results':worlds}
    dump(out/'all_responses.json',payload)
    write_report(out,payload)
    print(json.dumps({'status':'complete','generations':summary['n_new_generations'],'features':len(choices),
                      'identity_checks':summary['n_identity_checks'],'aggregate':aggregate},ensure_ascii=False))


def write_report(out,payload):
    encoded=json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    page='''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TSP 데이터·feature steering</title><style>body{max-width:1300px;margin:30px auto;padding:0 18px;font:16px/1.6 system-ui;color:#152132}table{border-collapse:collapse;width:100%;margin:18px 0}th,td{border:1px solid #ddd;padding:7px;text-align:left}details{padding:10px;border:1px solid #ddd;margin:12px 0}pre{white-space:pre-wrap;background:#f4f6f8;padding:10px}.note{background:#fff3d5;padding:14px}nav{display:flex;flex-wrap:wrap;gap:12px}select{font:inherit;padding:5px}.good{background:#e2f5e9}</style>
<h1>함정 민감 쌍(TSP): 데이터와 feature steering</h1><p>TSP는 대조군 정답·지정 함정답의 대비다. 보강본의 엄격 TSP는 두 대조군 정답과 두 함정 표현의 함정답을 모두 요구한다.</p>
<p class="note">원본360상황과 그중175상황의 함정 표현 보강본을 구분한다. 보강본은 새175상황이 아니다. 응답을 보고 선별한 탐색적 개입이며, 새로운 문장 틀에서의 독립 검증이 아니다. Feature 억제는 현재 계수의 decoder 기여를 빼고, 강화는 원본 발견용 양수 계수 중앙값만큼 더한다. 개입은 입력 마지막 위치 한 곳이며 생성 토큰은 수정하지 않는다.</p>
<div id="overview"></div><h2>대조군을 유지한 교정과 손상</h2><p>분모는 새 기준선에서도 TSP가 재현되고 선택 feature가 있는 상황이다. 엄격 교정은 두 함정 답이 모두 정답이 되고 두 대조군도 정답인 경우다. 난수0·1·2는 같은 상황을 반복한 대조 방향이며 새 상황 수로 세지 않는다.</p><div id="summary"></div>
<h2>실제 질문과 응답</h2><nav><label>모델 <select id="model"></select></label><label>자료 <select id="dataset"><option value="rewrite175_strict">보강 엄격TSP</option><option value="core360">원본TSP</option></select></label><label>유형 <select id="family"></select></label><label>개입 <select id="arm"></select></label><label><input type="checkbox" id="changed" checked>판정이 변한 상황만</label></nav><div id="cases"></div>
<script id="data" type="application/json">PAYLOAD</script><script>
const d=JSON.parse(document.getElementById('data').textContent),$=x=>document.getElementById(x),esc=x=>String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function table(headers,rows){return '<table><tr>'+headers.map(x=>'<th>'+esc(x)+'</th>').join('')+'</tr>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+esc(x)+'</td>').join('')+'</tr>').join('')+'</table>'}
$('overview').innerHTML='<p>총 '+d.summary.n_new_generations+'회 새 응답 · '+d.summary.n_selected_features+'개 feature · '+d.summary.n_identity_checks+'회 무개입 동등성 검사 통과.</p>'+table(['모델','원본TSP/360','보강 엄격TSP/175','새 기준선 보강 재현','feature 없는 유형'],Object.entries(d.summary.models).map(([m,x])=>[m,d.dataset_summary.core.models[m].n_TSP,d.dataset_summary.rewrite.models[m].strict_TSP,x.new_baseline_TSP_reproduced.rewrite175_strict||0,JSON.stringify(x.skipped_families_no_primary_qualified_feature)]));
$('summary').innerHTML=table(['모델','자료','K','개입','분모','엄격 교정','부분 교정·대조 유지','대조군 손상'],d.summary.summary_rows.map(x=>[x.model,x.dataset,x.top_k,x.arm,x.n_reproduced_TSP_worlds,x.strict_rescue,x.any_trap_correct_controls_preserved,x.control_harm]));
function opts(el,arr){el.replaceChildren();for(const x of arr){let o=document.createElement('option');o.value=x;o.textContent=x;el.append(o)}}
opts($('model'),Object.keys(d.summary.models));opts($('arm'),['remove','add_reference','remove_random0','remove_random1','remove_random2','add_reference_random0','add_reference_random1','add_reference_random2','identity']);
function families(){opts($('family'),['all',...new Set(d.world_results.filter(w=>w.model===$('model').value&&w.dataset===$('dataset').value).map(w=>w.family))]);render()}
function render(){const m=$('model').value,ds=$('dataset').value,a=$('arm').value,f=$('family').value;
const ww=d.world_results.filter(w=>w.model===m&&w.dataset===ds&&w.arm===a&&(f==='all'||w.family===f)&&(!$('changed').checked||w.any_outcome_changed));let parts=['<p>'+ww.length+'개 상황·feature 결과</p>'];
for(const w of ww){let group=d.cohorts[m].find(c=>c.dataset===ds&&c.scenario_id===w.scenario_id);parts.push('<details'+(w.strict_rescue?' class="good"':'')+'><summary>'+esc(w.scenario_id+' · '+w.family+' · K'+w.top_k+' L'+w.layer+' #'+w.feature_id+' · 교정 '+w.strict_rescue+' · 대조 손상 '+w.control_harm)+'</summary><p>'+esc(w.feature_namespace)+'</p>');
for(const c of group.cases){let b=d.baseline[m][c.case_id],r=d.rows.find(r=>r.model_key===m&&r.case_id===c.case_id&&r.feature_namespace===w.feature_namespace&&r.arm===a);parts.push('<h3>'+esc(c.intervention_role)+'</h3><pre>'+esc(c.question)+'</pre><p>기준선: '+esc(b.score_text)+' ['+esc(b.outcome)+'] → 개입: '+esc(r.score_text)+' ['+esc(r.outcome)+']</p><p>feature 계수 '+r.diagnostics.pre_coefficient.toPrecision(4)+' → '+r.diagnostics.post_coefficient.toPrecision(4)+' · 상태 대비 개입 크기 '+(100*r.diagnostics.relative_effective_delta_norm).toFixed(2)+'%</p>')}
parts.push('</details>')}$('cases').innerHTML=parts.join('')}
for(const id of ['model','dataset'])$(id).onchange=families;for(const id of ['family','arm','changed'])$(id).onchange=render;families();</script></html>'''
    (out/'report.html').write_text(page.replace('PAYLOAD',encoded),encoding='utf-8')


if __name__=='__main__':main()
