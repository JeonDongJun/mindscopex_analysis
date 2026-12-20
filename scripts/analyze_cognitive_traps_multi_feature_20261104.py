"""World-paired multi-feature readouts; separate constituent effects and CF damage."""
import csv
import hashlib
import html
import json
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/cognitive_traps_multi_feature_20261104'
SOURCE=ROOT/'_workspace/cognitive_traps_multi_feature_20261104/source'

def readout(baseline,edited):
    assert set(baseline)==set(edited)
    controls=[k for k in baseline if k in ('control','source_control','matched_control')]
    traps=[k for k in baseline if k in ('trap','candidate','wrapper_replication')]
    probes=[k for k in baseline if k.startswith('probe_')]
    assert controls and traps and len(probes)==2
    base_tsp=all(baseline[k]['outcome']=='correct' for k in controls) and all(baseline[k]['outcome']=='lure' for k in traps)
    controls_ok=all(edited[k]['outcome']=='correct' for k in controls)
    strict=base_tsp and controls_ok and all(edited[k]['outcome']=='correct' for k in traps)
    cf_harm=sum(baseline[k]['outcome']=='correct' and edited[k]['outcome']!='correct' for k in probes)
    return {'baseline_TSP':base_tsp,'strict_rescue':strict,
        'partial_rescue':base_tsp and controls_ok and any(edited[k]['outcome']=='correct' for k in traps),
        'strict_rescue_all_CF_correct':strict and all(edited[k]['outcome']=='correct' for k in probes),
        'strict_rescue_no_CF_damage':strict and cf_harm==0,
        'control_harm':any(baseline[k]['outcome']=='correct' and edited[k]['outcome']!='correct' for k in controls),
        'CF_harm':cf_harm>0,'CF_harmed_cases':cf_harm,
        'n_CF_baseline_correct':sum(baseline[k]['outcome']=='correct' for k in probes),
        'all_CF_baseline_correct':all(baseline[k]['outcome']=='correct' for k in probes),
        'any_outcome_changed':any(baseline[k]['outcome']!=edited[k]['outcome'] for k in baseline),
        'any_TSP_outcome_changed':any(baseline[k]['outcome']!=edited[k]['outcome'] for k in controls+traps),
        'uncertain_or_truncated':any(r['outcome'] in ('manual_review','truncated') for r in edited.values())}

def load(p):return json.loads(p.read_text(encoding='utf-8'))
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def csv_write(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    assert load(OUT/'completion.json')['status']=='complete'
    report=OUT/'report';report.mkdir(exist_ok=True)
    plan=load(SOURCE/'plan.json');banks=load(SOURCE/'banks.json')['banks'];cohorts=load(SOURCE/'cohorts.json')['models']
    all_rows=[];baseline={};world_rows=[];model_summary={}
    for m in plan['model_order']:
        folder=OUT/'runs'/m;done=load(folder/'completion.json')
        for n,item in done['artifacts'].items():assert sha(folder/n)==item['sha256']
        bb={r['case_id']:r for r in map(json.loads,(folder/'baseline.jsonl').read_text().splitlines())};baseline[m]=bb
        rows=list(map(json.loads,(folder/'interventions.jsonl').read_text().splitlines()));all_rows+=rows
        identities=list(map(json.loads,(folder/'identities.jsonl').read_text().splitlines()))
        assert len(identities)==len(bb)==plan['planned'][m]['baselines']
        assert len(rows)==plan['planned'][m]['interventions']
        for r in identities:assert r['generated_ids']==bb[r['case_id']]['generated_ids']
        grouped=defaultdict(dict)
        for r in rows:grouped[(r['bank_id'],r['configuration'],r['sign'],r['kind'],r['dataset'],r['scenario_id'])][r['role']]=r
        coverage={}
        for group in cohorts[m]:
            b={c['intervention_role']:bb[c['case_id']] for c in group['cases']}
            coverage[group['dataset'],group['scenario_id']]=readout(b,b)
            for bank in banks:
                if bank['model_key']!=m or bank['family']!=group['family']:continue
                for config in bank['configurations']:
                    kinds=['feature']+([f'random{j}' for j in range(3)] if config['is_joint'] else [])
                    for sign in (-1,1):
                        for kind in kinds:
                            r=grouped[bank['bank_id'],config['name'],sign,kind,group['dataset'],group['scenario_id']]
                            metric=readout(b,r)
                            world_rows.append({'model':m,'dataset':group['dataset'],'scenario_id':group['scenario_id'],'family':group['family'],
                                'bank_id':bank['bank_id'],'K':bank['top_k'],'configuration':config['name'],'n_features':len(config['members']),
                                'members':','.join(str(j) for j in config['members']),'same_layer':config['same_layer'],'is_joint':config['is_joint'],
                                'sign':sign,'kind':kind,**metric})
        model_summary[m]={'baseline_inputs':len(bb),'identity_checks':len(identities),'intervention_generations':len(rows),
            'baseline_exact_token_reproduction':sum(r['same_tokens_as_previous'] for r in bb.values()),
            'original_TSP_cohort_worlds':len(cohorts[m]),'baseline_TSP_reproduced':sum(x['baseline_TSP'] for x in coverage.values()),
            'worlds_with_multifeature_bank':sum(any(b['model_key']==m and b['family']==g['family'] for b in banks) for g in cohorts[m]),
            'all_CF_initially_correct_worlds':sum(x['all_CF_baseline_correct'] for x in coverage.values())}
    lookup={(w['bank_id'],w['configuration'],w['sign'],w['kind'],w['dataset'],w['scenario_id']):w for w in world_rows}
    for w in world_rows:
        bank=next(b for b in banks if b['bank_id']==w['bank_id']);config=next(c for c in bank['configurations'] if c['name']==w['configuration'])
        singles=[lookup[w['bank_id'],f'single_{j}',w['sign'],'feature',w['dataset'],w['scenario_id']] for j in config['members']]
        all_singles=[lookup[w['bank_id'],f'single_{j}',w['sign'],'feature',w['dataset'],w['scenario_id']] for j in range(len(bank['features']))]
        w['joint_only_vs_constituents']=w['is_joint'] and w['kind']=='feature' and w['strict_rescue'] and not any(s['strict_rescue'] for s in singles)
        w['joint_only_vs_all_bank_singles']=w['is_joint'] and w['kind']=='feature' and w['strict_rescue'] and not any(s['strict_rescue'] for s in all_singles)
        w['joint_only_CF_specific']=w['joint_only_vs_all_bank_singles'] and w['strict_rescue_all_CF_correct']
        null=[lookup[w['bank_id'],w['configuration'],w['sign'],f'random{j}',w['dataset'],w['scenario_id']] for j in range(3)] if w['is_joint'] else []
        w['strict_rescue_absent_in_all_3_nulls']=w['is_joint'] and w['kind']=='feature' and w['strict_rescue'] and not any(n['strict_rescue'] for n in null)
    aggregates=[]
    gg=defaultdict(list)
    for w in world_rows:gg[w['model'],w['dataset'],w['bank_id'],w['configuration'],w['sign'],w['kind']].append(w)
    metrics=('strict_rescue','partial_rescue','strict_rescue_all_CF_correct','strict_rescue_no_CF_damage','control_harm','CF_harm','any_TSP_outcome_changed',
        'joint_only_vs_constituents','joint_only_vs_all_bank_singles','joint_only_CF_specific','strict_rescue_absent_in_all_3_nulls')
    for (m,ds,bank,config,sign,kind),ww in gg.items():
        used=[w for w in ww if w['baseline_TSP']];first=ww[0]
        row={'model':m,'dataset':ds,'bank_id':bank,'family':first['family'],'K':first['K'],'configuration':config,'n_features':first['n_features'],
            'same_layer':first['same_layer'],'is_joint':first['is_joint'],'sign':sign,'kind':kind,'n_worlds':len(ww),'n_baseline_TSP':len(used)}
        row.update({k:sum(w[k] for w in used) for k in metrics});aggregates.append(row)
    for m,x in model_summary.items():
        ww=[w for w in world_rows if w['model']==m and w['kind']=='feature']
        x['joint_strict_rescued_worlds_any_setting']=sorted({w['scenario_id'] for w in ww if w['is_joint'] and w['strict_rescue']})
        x['single_strict_rescued_worlds_any_setting']=sorted({w['scenario_id'] for w in ww if not w['is_joint'] and w['strict_rescue']})
        x['joint_only_worlds_same_sign_within_bank']=sorted({w['scenario_id'] for w in ww if w['joint_only_vs_all_bank_singles']})
        x['joint_only_and_all_CF_correct_worlds']=sorted({w['scenario_id'] for w in ww if w['joint_only_CF_specific']})
    summary={'status':'complete','models':model_summary,'n_completed_generations':sum(x['baseline_inputs']+x['identity_checks']+x['intervention_generations'] for x in model_summary.values()),
        'banks':len(banks),'features':sum(len(b['features']) for b in banks),'budget_fraction':plan['budget_fraction'],
        'all_identity_checks_passed':True,'scope':'Exploratory fixed-cohort comparisons. Union counts across settings are descriptive, not a held-out optimized policy or a formal interaction test.',
        'same_layer_and_across_layer_sets_distinguished':True,'aggregates':aggregates}
    dump(report/'summary.json',summary);dump(report/'world_results.json',{'worlds':world_rows})
    csv_write(report/'aggregate.csv',aggregates);csv_write(report/'world_results.csv',world_rows)
    raw=[]
    cases_by_model={m:{c['case_id']:c for g in co for c in g['cases']} for m,co in cohorts.items()}
    for r in all_rows:
        c=cases_by_model[r['model']][r['case_id']]
        raw.append({k:r[k] for k in ('model','dataset','scenario_id','family','role','case_id','bank_id','configuration','sign','kind','is_joint','same_layer','score_text','outcome','baseline_response','baseline_outcome','budget','effective_total_delta_norm')}|
            {'question':c['question'],'gold':c['answer_spec']['gold']['canonical'],'lure':c['answer_spec']['lure']['canonical']})
    csv_write(report/'all_response_comparisons.csv',raw)
    payload={'summary':summary,'banks':[{**b,'features':[{k:f[k] for k in ('layer','feature_id','feature_namespace','reference_coefficient')} for f in b['features']]} for b in banks],
        'worlds':world_rows,'rows':raw,'cohorts':cohorts,'baseline':baseline}
    write_html(report,payload)
    print(json.dumps({k:v for k,v in summary.items() if k!='aggregates'},ensure_ascii=False))

def write_html(report,payload):
    encoded=json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    page='''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>다중 feature steering</title>
<style>body{max-width:1300px;margin:28px auto;padding:0 18px;font:16px/1.6 system-ui;color:#152132}table{border-collapse:collapse;width:100%;margin:15px 0}th,td{border:1px solid #ddd;padding:7px}details{border:1px solid #ddd;padding:10px;margin:10px 0}pre{white-space:pre-wrap;background:#f4f6f8;padding:10px}.note{background:#fff3d5;padding:12px}nav{display:flex;gap:12px;flex-wrap:wrap}select{font:inherit;padding:5px}</style>
<h1>단일·다중 SAE feature steering 비교</h1><p class="note">기존 유형 관련 후보를2개 또는 최대5개 묶어 개입했다. 각 구성원을 단독으로 편집한 조건도 같은5% 총 노름 예산을 쓴다. 층이 다른 feature는 자기 층에서 각각 편집한다. 입력 끝 위치만 바꾸며 생성 토큰은 편집하지 않는다. 난수 방향은 결합 조건의 층별 편집 크기까지 맞췄다. 여러 설정 중 한 번이라도 성공한 상황의 합집합은 탐색적 수치다.</p>
<div id="overview"></div><p>엄격 교정은 함정 표현 모두 정답·대조군 모두 정답이다. CF까지 교정은 반사실 조건2개도 정답인 경우다. CF 손상은 원래 정답인 반사실 답이 오답·판정 유보·길이 잘림으로 바뀐 경우다. 여러 feature를 묶었다는 것만으로 기능적 상호작용을 입증하지는 않는다.</p>
<nav><label>모델 <select id="model"></select></label><label>유형·SAE <select id="bank"></select></label><label>결합 <select id="config"></select></label><label>방향 <select id="sign"><option value="-1">음 방향</option><option value="1">양 방향</option></select></label><label><input type="checkbox" id="changed" checked>판정 변화만</label></nav><div id="info"></div><div id="results"></div>
<script id="data" type="application/json">PAYLOAD</script><script>
const d=JSON.parse(document.getElementById('data').textContent),$=x=>document.getElementById(x),esc=x=>String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function table(head,rows){return '<table><tr>'+head.map(x=>'<th>'+esc(x)+'</th>').join('')+'</tr>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+esc(x)+'</td>').join('')+'</tr>').join('')+'</table>'}
$('overview').innerHTML='<p>완료 응답 '+d.summary.n_completed_generations+'회 · '+d.summary.features+'개 feature · '+d.summary.banks+'개 모델·유형·SAE 묶음</p>'+table(['모델','단독에서 교정된 상황 합집합','결합에서 교정된 상황 합집합','같은 방향 단독은 실패·결합만 교정','그중CF2개도 정답'],Object.entries(d.summary.models).map(([m,x])=>[m,x.single_strict_rescued_worlds_any_setting.length,x.joint_strict_rescued_worlds_any_setting.length,x.joint_only_worlds_same_sign_within_bank.length,x.joint_only_and_all_CF_correct_worlds.length]));
function opts(el,rows){el.replaceChildren();for(const [v,t] of rows){let o=document.createElement('option');o.value=v;o.textContent=t;el.append(o)}}
opts($('model'),Object.keys(d.summary.models).map(m=>[m,m]));$('model').value='9b';
function banks(){opts($('bank'),d.banks.filter(b=>b.model_key===$('model').value).map(b=>[b.bank_id,b.family+' · K'+b.top_k]));configs()}
function configs(){let b=d.banks.find(b=>b.bank_id===$('bank').value);opts($('config'),b.configurations.map(c=>[c.name,c.name+' · '+c.members.length+' features · '+(c.same_layer?'같은 층':'여러 층')]));$('config').value='joint2';render()}
function render(){let b=d.banks.find(b=>b.bank_id===$('bank').value),conf=$('config').value,sign=Number($('sign').value);if(!b)return;
$('info').innerHTML=table(['번호','층','feature ID','정확한namespace'],b.features.map((f,i)=>[i,f.layer,f.feature_id,f.feature_namespace]));let rows=d.summary.aggregates.filter(x=>x.bank_id===b.bank_id&&x.configuration===conf&&x.sign===sign);
let parts=[table(['자료','방향 대조','분모','엄격 교정','부분 교정','CF2개도 정답','대조 정답 유지 실패','CF 손상'],rows.map(x=>[x.dataset,x.kind,x.n_baseline_TSP,x.strict_rescue,x.partial_rescue,x.strict_rescue_all_CF_correct,x.control_harm,x.CF_harm]))];
let worlds=d.worlds.filter(w=>w.bank_id===b.bank_id&&w.configuration===conf&&w.sign===sign&&w.kind==='feature'&&(!$('changed').checked||w.any_outcome_changed));
for(const w of worlds){parts.push('<details><summary>'+esc(w.scenario_id+' · '+w.dataset+' · 엄격 교정 '+w.strict_rescue+' · 단독 대비 결합만 교정 '+w.joint_only_vs_all_bank_singles+' · CF 손상 '+w.CF_harm)+'</summary>');let rr=d.rows.filter(r=>r.model===w.model&&r.scenario_id===w.scenario_id&&r.dataset===w.dataset&&r.bank_id===w.bank_id&&r.configuration===w.configuration&&r.sign===sign&&r.kind==='feature');for(const r of rr)parts.push('<h3>'+esc(r.role)+'</h3><pre>'+esc(r.question)+'</pre><p>정답: '+esc(r.gold)+'<br>기준선: '+esc(r.baseline_response)+' ['+esc(r.baseline_outcome)+'] → 개입: '+esc(r.score_text)+' ['+esc(r.outcome)+']</p>');parts.push('</details>')}
parts.push('<p>현재 표시 '+worlds.length+'상황. 모든 실제 단독·결합·난수 응답은 all_response_comparisons.csv에 있다.</p>');$('results').innerHTML=parts.join('')}
$('model').onchange=banks;$('bank').onchange=configs;for(const id of ['config','sign','changed'])$(id).onchange=render;banks();</script></html>'''
    (report/'report.html').write_text(page.replace('PAYLOAD',encoded),encoding='utf-8')

if __name__=='__main__':main()
