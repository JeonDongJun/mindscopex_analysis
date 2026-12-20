"""Conservative fixed-panel Qwen transfer readout; never changes source grades."""
import collections
import copy
import csv
import html
import json
from pathlib import Path
from scripts import ct_or_observed_qwen_20261108 as q
from scripts import ct_or_observed_dataset_20261108 as d

ROOT=d.ROOT;OUT=q.OUT;REPORT=OUT/'report'
MODEL_ORDER=('Qwen/Qwen3.5-2B',*q.MODELS)


def csv_write(path,rows):
    if not rows:return
    with path.open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)


def api_valid(row):
    return d.valid_response(row) and bool(row.get('response','').strip()) and row['grade']['outcome']!='not_evaluable'


def native_valid(row):
    return row['status']=='ok' and row['native_off_template_verified'] and not row['visible_thinking_tags'] and not row['truncated'] and bool(row['response'].strip())


def tsp(c,t):
    return c['valid'] and t['valid'] and c['grade']['outcome']=='correct' and t['grade']['outcome']=='lure'


def metrics(rows):
    pairs=collections.defaultdict(dict)
    for r in rows:pairs[r['parent_scenario_id']][r['role']]=r
    assert all(set(p)=={'control','trap'} for p in pairs.values())
    n=len(pairs);cc=sum(p['control']['valid'] and p['control']['grade']['outcome']=='correct' for p in pairs.values())
    tc=sum(p['trap']['valid'] and p['trap']['grade']['outcome']=='correct' for p in pairs.values())
    tl=sum(p['trap']['valid'] and p['trap']['grade']['outcome']=='lure' for p in pairs.values())
    cl=sum(p['control']['valid'] and p['control']['grade']['outcome']=='lure' for p in pairs.values())
    tt=sum(tsp(p['control'],p['trap']) for p in pairs.values())
    return {'worlds':n,'control_correct':cc,'trap_correct':tc,'trap_lure':tl,'control_lure':cl,'TSP':tt,
        'TSP_among_control_correct':tt/cc if cc else None,'TSP_over_all':tt/n if n else None,
        'control_accuracy':cc/n if n else None,'trap_accuracy':tc/n if n else None,'trap_lure_rate':tl/n if n else None,
        'control_manual':sum(p['control']['grade']['outcome']=='manual_review' for p in pairs.values()),
        'trap_manual':sum(p['trap']['grade']['outcome']=='manual_review' for p in pairs.values()),
        'control_invalid':sum(not p['control']['valid'] for p in pairs.values()),
        'trap_invalid':sum(not p['trap']['valid'] for p in pairs.values())}


def main():
    REPORT.mkdir(exist_ok=True)
    plan=d.read(OUT/'run_plan.json')
    for p,h in plan['sources'].items():assert d.sha(ROOT/p)==h
    assert d.sha(OUT/'fixed_eval_cases.json')==plan['eval_cases_sha256']
    cases=d.read(OUT/'fixed_eval_cases.json')['cases'];byid={c['case_id']:c for c in cases}
    rows=copy.deepcopy(d.jsonl(OUT/'off/responses.jsonl'));assert len(rows)==828
    assert len({r['job_id']for r in rows})==828
    for r in rows:r['valid']=api_valid(r);r['execution_protocol']='hosted_OFF'
    native=OUT/'native_2b/recovered'
    complete=d.read(native/'run/complete.json');assert complete['complete']
    assert d.sha(native/'run/behavior.jsonl')==complete['behavior_sha256']
    assert d.sha(native/'run/model_receipt.json')==complete['model_receipt_sha256']
    np=d.read(OUT/'native_2b/plan.json');assert d.sha(native/'cases.json')==np['cases_sha256']
    assert d.sha(native/'worker.py')==np['worker_sha256']
    native_rows=d.jsonl(native/'run/behavior.jsonl');assert len(native_rows)==276
    for r in native_rows:
        c=byid[r['case_id']]
        # Zero here is the native empty-think-template mode signal to the same
        # frozen scorer, NOT an API-reported reasoning-token measurement.
        ev={'reasoning_tokens':0,'trace_fields':[],'visible_thinking_tags':r['visible_thinking_tags']}
        r['grade']=q.grading.grade(c,r['response'],'length'if r['truncated'] else 'stop',ev)
        r['valid']=native_valid(r);r['execution_protocol']='native_BF16_OFF'
        r['mode_evidence_source']='native_verified_empty_think_template; no API reasoning telemetry claimed'
        rows.append(r)
    assert len(rows)==1104
    grouped=collections.defaultdict(list);pairs=collections.defaultdict(dict)
    for r in rows:
        c=byid[r['case_id']];r['historical_control_evidence_level']=c['evidence_level']
        grouped[r['model']].append(r);pairs[(r['model'],r['parent_scenario_id'])][r['role']]=r
    assert set(grouped)==set(MODEL_ORDER)
    assert all(len(rr)==276 for rr in grouped.values())
    for model,rr in grouped.items():
        assert {r['case_id'] for r in rr}==set(byid)
        assert len({r['case_id'] for r in rr})==len(rr)
    taxonomy=d.read(ROOT/'experiments/datasets/releases/ct_or_frontier_observed/v1.1.0.json')['types']
    traps={c['scenario_id']:c for c in cases if c['role']=='trap'}
    model_results=[];family_rows=[];tier_rows=[];pair_rows=[]
    common=set(traps)
    for model in MODEL_ORDER:
        rr=grouped[model];m=dict(model=model,**metrics(rr));m['protocol']=rr[0]['execution_protocol'];model_results.append(m)
        good={wid for (mm,wid),p in pairs.items() if mm==model and p['control']['valid'] and p['control']['grade']['outcome']=='correct'}
        common&=good
        for t in taxonomy:
            family_rows.append(dict(model=model,family=t['family'],name_ko=t['name_ko'],**metrics([r for r in rr if r['family']==t['family']])))
        for tier in sorted({c['evidence_level'] for c in traps.values()}):
            ids={w for w,c in traps.items() if c['evidence_level']==tier}
            tier_rows.append(dict(model=model,historical_evidence_level=tier,**metrics([r for r in rr if r['parent_scenario_id']in ids])))
        eligible_families=[r['TSP_among_control_correct']for r in family_rows if r['model']==model and r['TSP_among_control_correct']is not None]
        m['type_macro_TSP_among_control_correct']=sum(eligible_families)/len(eligible_families)if eligible_families else None
        m['type_macro_eligible_families']=len(eligible_families)
        for wid in traps:
            p=pairs[(model,wid)];c,t=p['control'],p['trap'];case=traps[wid]
            pair_rows.append({'model':model,'parent_world_id':wid,'family':case['family'],'historical_evidence_level':case['evidence_level'],
                'control_outcome':c['grade']['outcome'],'trap_outcome':t['grade']['outcome'],'TSP':tsp(c,t),
                'control_valid':c['valid'],'trap_valid':t['valid'],'control_response':c['response'],'trap_response':t['response'],
                'gold':case['answer_spec']['gold']['canonical'],'designated_lure':case['answer_spec']['lure']['canonical'],
                'control_question':byid[c['case_id']]['question'],'trap_question':case['question']})
    common_results=[dict(model=m,**metrics([r for r in grouped[m]if r['parent_scenario_id']in common]))for m in MODEL_ORDER]
    common_hosted=set(traps)
    for m in q.MODELS:
        common_hosted&={wid for (mm,wid),p in pairs.items()if mm==m and p['control']['valid'] and p['control']['grade']['outcome']=='correct'}
    all_tsp=set.intersection(*[{p['parent_world_id']for p in pair_rows if p['model']==m and p['TSP']}for m in MODEL_ORDER])
    summary={'dataset_id':'CT-OR-Frontier-Observed-v1.1','dataset_sha256':plan['dataset_pointer_snapshot']['dataset_sha256'],
        'n_worlds':138,'n_models':4,'n_inputs_per_model':276,'n_responses':1104,'hosted_responses':828,'native_responses':276,
        'reasoning':'OFF only; hosted reported0 without traces, native verified empty-think template and no generated tags.',
        'source_dataset_unchanged':True,'extra_diagnostic_control_world':plan['extra_control_world'],
        'models':model_results,'families':family_rows,'historical_evidence_tiers':tier_rows,
        'common_control_correct_worlds':len(common),'common_control_correct_world_ids':sorted(common),'common_control_results':common_results,
        'common_hosted_control_correct_worlds':len(common_hosted),
        'all_four_TSP_world_ids':sorted(all_tsp),
        'common_hosted_control_results':[dict(model=m,**metrics([r for r in grouped[m]if r['parent_scenario_id']in common_hosted]))for m in q.MODELS],
        'TSP_definition':'valid correct current control AND valid designated-lure current trap from same model and execution protocol, one observed pair/world; not repeated stability.',
        'comparability':'2B native pinned revision BF16 L4;9B DeepInfra advertised BF16;27B Novita advertised BF16;35B-A3B DeepInfra advertised FP8. Model size, MoE, quantization and serving stack effects are not isolated.',
        'known_API_cost_USD':sum(r.get('usage',{}).get('cost',0) for r in rows),
        'grading':'Same pre-existing frozen grader for all4models. Manual/unresolved responses kept, source grades retained; no posthoc model-specific rules.',
        'historical_label_policy':'New Qwen results do not alter the frontier-based selection or control-evidence tiers.'}
    d.dump(REPORT/'summary.json',summary);csv_write(REPORT/'models.csv',model_results)
    csv_write(REPORT/'families.csv',family_rows);csv_write(REPORT/'historical_evidence_tiers.csv',tier_rows)
    csv_write(REPORT/'pairs.csv',pair_rows)
    csv_write(REPORT/'responses.csv',[{'model':r['model'],'case_id':r['case_id'],'scenario_id':r['parent_scenario_id'],'family':r['family'],'role':r['role'],
        'valid':r['valid'],'outcome':r['grade']['outcome'],'response':r['response'],'execution_protocol':r['execution_protocol']}for r in rows])
    d.dump(REPORT/'TSP_pairs.json',{'pairs':[r for r in pair_rows if r['TSP']]})
    d.dump(REPORT/'normalized_graded_responses.json',{'rows':rows})
    # Full text and exact responses remain inspectable without exposing gold to inference.
    esc=lambda x:html.escape(str(x));cards=[]
    for p in pair_rows:
        cards.append('<details data-model="'+esc(p['model'])+'" data-family="'+esc(p['family'])+'"><summary>'+esc(p['model'])+' · '+esc(p['family'])+' · '+esc(p['parent_world_id'])+' · TSP='+str(p['TSP'])+'</summary><p>Gold: '+esc(p['gold'])+' · Lure: '+esc(p['designated_lure'])+'</p><div class="grid"><section><b>Control · '+esc(p['control_outcome'])+'</b><pre>'+esc(p['control_question'])+'</pre><blockquote>'+esc(p['control_response'])+'</blockquote></section><section><b>Trap · '+esc(p['trap_outcome'])+'</b><pre>'+esc(p['trap_question'])+'</pre><blockquote>'+esc(p['trap_response'])+'</blockquote></section></div></details>')
    table='<table><tr><th>Model</th><th>Control correct /138</th><th>Trap correct /138</th><th>Trap lure /138</th><th>TSP</th><th>TSP/control-correct</th></tr>'+''.join('<tr><td>'+esc(r['model'])+'</td>'+''.join('<td>'+esc(r[k])+'</td>'for k in ('control_correct','trap_correct','trap_lure','TSP'))+'<td>'+f'{100*r["TSP_among_control_correct"]:.1f}%'+'</td></tr>'for r in model_results)+'</table>'
    page='<!doctype html><html><meta charset="utf-8"><title>CT-OR v1.1 Qwen OFF</title><style>body{font:16px/1.6 system-ui;max-width:1400px;margin:30px auto;padding:0 20px;background:#f5f7fa}table{border-collapse:collapse}td,th{border:1px solid #bbc;padding:8px}details{background:white;padding:12px;margin:10px 0;border:1px solid #ccd}.grid{display:grid;grid-template-columns:1fr 1fr;gap:20px}pre{white-space:pre-wrap}select{margin:15px;padding:8px}blockquote{background:#eef;padding:10px}@media(max-width:800px){.grid{grid-template-columns:1fr}}</style><h1>CT-OR Frontier-Observed v1.1 · Qwen OFF</h1><p>138 worlds × 2 inputs × 4 models = 1,104 fresh responses. TSP = current control correct AND designated trap lure. Mixed native/hosted protocols and precisions; no pure model-size ranking. Historical control tiers remain separate.</p>'+table+'<p><a href="summary.json">Machine-readable summary</a> · <a href="families.csv">By type</a> · <a href="pairs.csv">All pairs</a></p><label>Model<select id="model"><option value="">All</option>'+''.join('<option>'+esc(m)+'</option>'for m in MODEL_ORDER)+'</select></label><label>Type<select id="family"><option value="">All</option>'+''.join('<option>'+esc(t['family'])+'</option>'for t in taxonomy)+'</select></label>'+''.join(cards)+'<script>function filter(){for(const e of document.querySelectorAll("details")){e.hidden=(model.value&&e.dataset.model!==model.value)||(family.value&&e.dataset.family!==family.value)}}model.onchange=filter;family.onchange=filter;</script></html>'
    (REPORT/'report.html').write_text(page,encoding='utf-8')
    print(json.dumps({'models':model_results,'common_control_worlds':len(common),'common_results':common_results},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
