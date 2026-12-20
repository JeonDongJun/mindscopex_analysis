"""Report frozen SAE policies, actual answer correction and paired safety."""
import argparse,collections,csv,hashlib,html,json,zipfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def rows(p):return[json.loads(s)for s in Path(p).read_text(encoding='utf-8').splitlines()if s.strip()]if Path(p).exists()else[]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def correct(r):return bool(r['valid']and r['grade']['outcome']=='correct')
def csvout(p,data):
    if not data:return
    fields=list(dict.fromkeys(k for r in data for k in r))
    with Path(p).open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fields);w.writeheader()
        for r in data:w.writerow({k:json.dumps(v,ensure_ascii=False)if isinstance(v,(list,dict))else v for k,v in r.items()})


def summarize(model,condition,data,baseline,worlds):
    grouped=collections.defaultdict(dict)
    for r in data:
        assert r['role']not in grouped[r['world_id']],'Duplicate role in a policy/world'
        grouped[r['world_id']][r['role']]=r
    result=collections.Counter();perworld=[];compliance=[];offtarget=[];fractions=[]
    for wid,rr in grouped.items():
        assert'control'in rr and'trap'in rr
        w=worlds[wid];c,t=rr['control'],rr['trap'];tc=correct(t);cc=correct(c)
        cfid=w['case_ids'].get('counterfactual');cfeligible=bool(cfid and correct(baseline[cfid]));cfok=correct(rr['counterfactual'])if'counterfactual'in rr else None
        result['n']+=1;result['trap_correct']+=tc;result['corrected_C_retained']+=tc and cc;result['control_damaged']+=not cc
        result['trap_lure']+=t['valid']and t['grade']['outcome']=='lure';result['trap_other']+=not tc and not(t['valid']and t['grade']['outcome']=='lure')
        result['CF_baseline_correct_n']+=cfeligible;result['CF_damaged']+=cfeligible and not cfok
        result['CF_present_n']+=bool(cfid);result['CF_correct_after_all']+=bool(cfok);result['CF_improved']+=bool(cfid and not cfeligible and cfok)
        result['strict_CF_success']+=cfeligible and tc and cc and cfok
        perworld.append({'model_key':model,'condition':condition,'world_id':wid,'family':w['family'],'trap_correct':tc,'control_correct':cc,
            'CF_eligible':cfeligible,'CF_correct':cfok,'strict_CF_success':bool(cfeligible and tc and cc and cfok),
            'trap_response':t['response'],'control_response':c['response'],'CF_response':rr.get('counterfactual',{}).get('response')})
        for r in rr.values():
            ed=r['edit']
            if'actual_fraction'in ed:fractions.append(ed['actual_fraction'])
            if'off_target_changed_count'in ed:offtarget.append(ed['off_target_changed_count'])
    return dict(model_key=model,condition=condition,**result,actual_fraction_median=float(np.median(fractions))if fractions else None,
        off_target_changed_median=float(np.median(offtarget))if offtarget else None),perworld


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--snapshot');args=ap.parse_args()
    base=ROOT/'results/ct_or_sae_steering_20261108';r=base/(args.snapshot+'/recovered')if args.snapshot else base/'recovered'
    out=base/('report_'+args.snapshot if args.snapshot else 'report');out.mkdir(exist_ok=True)
    plan=read(r/'plan.json');bank=read(r/'candidates.json');cases={(c['model_key'],c['case_id']):c for c in read(r/'cases.json')['cases']}
    assert sha(r/'worker.py')==plan['worker_sha256']
    assert sha(r/'native_helpers.py')==plan['native_helpers_sha256']and sha(r/'official_encoder.py')==plan['official_encoder_sha256']
    for name in('cases','metadata','candidates','vectors'):assert sha(r/(name+('.npz'if name=='vectors'else'.json')))==plan[name+'_sha256']
    for path,h in plan['source_sha256'].items():assert sha(r/path)==h
    configs={c['id']:c for c in bank['configs']};metrics=[];details=[];selections=[];responses=[];paired=[];examples=[];modelinfo=[];cohorts=[]
    models=[k for k in plan['model_order']if(r/'runs'/k/'complete.json').exists()]
    for key in models:
        folder=r/'runs'/key;complete=read(folder/'complete.json')
        for name,h in complete['artifacts'].items():assert sha(folder/name)==h['sha256']
        baseline={x['case_id']:x for x in rows(folder/'baseline.jsonl')};ev=rows(folder/'evaluation.jsonl')
        frozen=read(folder/'frozen_selection.json');fhash=sha(folder/'frozen_selection.json');bestfile=read(folder/'best_policies.json');best=bestfile['policies']
        assert not bestfile['uses_evaluation']and bestfile['selection_sha256']==fhash
        assert not frozen['uses_evaluation']and all(x['selection_sha256']==fhash for x in ev)
        worlds={w['world_id']:w for w in read(folder/'revalidation.json')['worlds']}
        dropped=[]
        for w in worlds.values():
            if w['native_TSP']and not w['fresh_native_TSP']:
                dropped.append({'world_id':w['world_id'],'family':w['family'],'split':w['analysis_split'],
                    'control_outcome':baseline[w['case_ids']['control']]['grade']['outcome'],'trap_outcome':baseline[w['case_ids']['trap']]['grade']['outcome']})
        cohorts.append({'model_key':key,'source_native_TSP':sum(w['native_TSP']for w in worlds.values()),
            'retained_native_TSP':sum(w['native_TSP']and w['fresh_native_TSP']for w in worlds.values()),
            'current_evaluation_TSP':sum(w['native_TSP']and w['fresh_native_TSP']and w['analysis_split']=='evaluation'for w in worlds.values()),
            'tested_evaluation_TSP':sum(w['native_TSP']and w['fresh_native_TSP']and w['analysis_split']=='evaluation'and w['family']in best for w in worlds.values()),
            'families_selected':list(best),'families_tested':sorted({w['family']for w in worlds.values()if w['native_TSP']and w['fresh_native_TSP']and w['analysis_split']=='evaluation'and w['family']in best}),
            'dropped':dropped,'source_response_exact':read(folder/'state_equivalence.json')['response_exact'],'baseline_n':len(baseline)})
        modelinfo.append(dict(complete,model_key=key,response_equivalence=read(folder/'state_equivalence.json')['response_exact'],
            baseline_generations=len(baseline),receipt=read(folder/'model_receipt.json')))
        policies=collections.defaultdict(list)
        for row in ev:
            responses.append(dict(row,baseline_response=baseline[row['case_id']]['response'],baseline_grade=baseline[row['case_id']]['grade']['outcome']))
            if row['condition'].startswith('SAE_')and row['condition']!='SAE_negative':policies[row['policy']].append(row)
            else:policies[row['condition']+('_s'+str(row['random_seed'])if row.get('random_seed')is not None else'')].append(row)
        for variant in('single','multi','overall'):
            chosen=[]
            for family,bestfam in best.items():
                if variant not in bestfam:continue
                p=bestfam[variant];c=configs[p['config_id']]
                chosen.extend(x for x in ev if x['family']==family and x['config_id']==p['config_id']and x['alpha']==p['alpha']and x['condition']=='SAE_'+c['mode'])
                selections.append(dict(model_key=key,variant=variant,family=family,**{k:v for k,v in p.items()if k!='family'},
                    features=c['features'],layer=c['layer'],repo_id=bank['checkpoints'][c['checkpoint_id']]['repo_id']))
            policies['best_'+variant]=chosen
        for name,data in policies.items():
            metric,pw=summarize(key,name,data,baseline,worlds)
            eval_families={x['family']for x in data}
            metric['positive_discovery_families']=sum(p[name[5:]]['positive_discovery_net']for f,p in best.items()if f in eval_families and name[5:]in p)if name.startswith('best_')else None
            metrics.append(metric);details.extend(pw)
        mm={name:{x['world_id']:x for x in details if x['model_key']==key and x['condition']==name}for name in('best_overall','best_single','best_multi','raw_same_site','legacy_raw')}
        for name in('raw_same_site','legacy_raw','best_single','best_multi'):
            counts=collections.Counter();common=set(mm['best_overall'])&set(mm[name])
            for wid in common:
                a=mm['best_overall'][wid];b=mm[name][wid];aa=a['trap_correct']and a['control_correct'];bb=b['trap_correct']and b['control_correct']
                counts['both_correct'if aa and bb else'SAE_only'if aa else'comparison_only'if bb else'both_failed']+=1
            paired.append(dict(model_key=key,comparison=name,n=len(common),**counts))
        for family,bestfam in best.items():
            p=bestfam['overall'];c=configs[p['config_id']]
            ww=[w for w in worlds.values()if w['native_TSP']and w['fresh_native_TSP']and w['analysis_split']=='evaluation'and w['family']==family]
            for w in ww:
                chosen={role:next(x for x in ev if x['world_id']==w['world_id']and x['role']==role and x['config_id']==p['config_id']and x['alpha']==p['alpha']and x['condition']=='SAE_'+c['mode'])for role in w['case_ids']}
                examples.append({'model_key':key,'family':family,'world_id':w['world_id'],'config':c,'alpha':p['alpha'],
                    'roles':{role:{'question':cases[(key,cid)]['question'],'baseline_response':baseline[cid]['response'],'SAE_response':chosen[role]['response'],
                        'baseline_correct':correct(baseline[cid]),'SAE_correct':correct(chosen[role]),'edit':chosen[role]['edit']}for role,cid in w['case_ids'].items()}})
    # Readback: a decoder-direction intervention need not clamp its latent coefficient.
    readbacks=[]
    for row in responses:
        if not row['condition'].startswith('SAE_')or row['condition']=='SAE_negative':continue
        cfg=configs[row['config_id']];ed=row['edit'];delta=np.array(ed['features_after'])-np.array(ed['features_before']);sign=np.sign([f['weight']for f in cfg['features']])
        readbacks.append({'model_key':row['model_key'],'condition':row['policy'],'world_id':row['world_id'],'role':row['role'],
            'intended_direction_compliance':float(np.mean(sign*delta>1e-6)),'n_selected_features':len(sign),
            'off_target_changed':ed['off_target_changed_count'],'active_Jaccard':ed['active_Jaccard'],'actual_fraction':ed['actual_fraction']})
    nulls=[];readback_summary=[]
    for key in models:
        for kind in('random_direction','random_feature'):
            rr=[x for x in metrics if x['model_key']==key and x['condition'].startswith(kind+'_s')]
            if rr:nulls.append({'model_key':key,'condition':kind,'seeds':len(rr),'n_per_seed':[x.get('n',0)for x in rr],
                'corrected_C_mean':float(np.mean([x.get('corrected_C_retained',0)for x in rr])),
                'corrected_C_min':min(x.get('corrected_C_retained',0)for x in rr),'corrected_C_max':max(x.get('corrected_C_retained',0)for x in rr),
                'control_damage_per_seed':[x.get('control_damaged',0)for x in rr],'CF_damage_per_seed':[x.get('CF_damaged',0)for x in rr]})
        for role in('trap','control','counterfactual'):
            rr=[x for x in readbacks if x['model_key']==key and x['role']==role]
            if rr:readback_summary.append({'model_key':key,'role':role,'n':len(rr),'direction_compliance_mean':float(np.mean([x['intended_direction_compliance']for x in rr])),
                'off_target_changed_median':float(np.median([x['off_target_changed']for x in rr]))})
    family_metrics=[]
    for key,condition,family in sorted({(x['model_key'],x['condition'],x['family'])for x in details}):
        rr=[x for x in details if(x['model_key'],x['condition'],x['family'])==(key,condition,family)]
        family_metrics.append({'model_key':key,'condition':condition,'family':family,'n':len(rr),
            'corrected_C_retained':sum(x['trap_correct']and x['control_correct']for x in rr),'control_damaged':sum(not x['control_correct']for x in rr),
            'CF_eligible':sum(x['CF_eligible']for x in rr),'CF_damaged':sum(x['CF_eligible']and not x['CF_correct']for x in rr),
            'strict_CF_success':sum(x['strict_CF_success']for x in rr)})
    summary={'models_completed':models,'all_four_complete':len(models)==4,'cohorts':cohorts,'hardware_blocked':read(r/'hardware_blocked.json')if(r/'hardware_blocked.json').exists()else{},
        'main_metrics':[m for m in metrics if m['condition']in('best_single','best_multi','best_overall','raw_same_site','legacy_raw','SAE_negative','reconstruction_only')],
        'paired':paired,'random_controls':nulls,'readback':readback_summary,'best_family_metrics':[x for x in family_metrics if x['condition']=='best_overall'],
        'new_experiment':'Actual full short-answer generation with SAE decoder steering, not activation discovery only.',
        'limits':plan['limitations']+['Type labels select the intervention policy; blind trap detection/routing was not tested.'],
        'selection':'Discovery only; earlier exposed evaluation cohort is exploratory.'}
    dump(out/'summary.json',summary);dump(out/'model_receipts.json',modelinfo);dump(out/'examples.json',examples)
    csvout(out/'conditions.csv',metrics);csvout(out/'cohorts.csv',cohorts);csvout(out/'families.csv',family_metrics);csvout(out/'worlds.csv',details);csvout(out/'selected_policies.csv',selections);csvout(out/'responses.csv',responses);csvout(out/'readback.csv',readbacks);csvout(out/'paired.csv',paired)
    plot(out,models,metrics)
    body='<!doctype html><meta charset="utf-8"><title>SAE steering</title><style>body{font:16px system-ui;max-width:1200px;margin:auto;padding:24px}pre{white-space:pre-wrap}img{max-width:100%}</style><h1>CT-OR SAE decoder steering</h1><p>Actual answer effects. Frozen discovery selection; small previously observed evaluation cohort.</p>'
    body+='<pre>'+html.escape(json.dumps(summary,ensure_ascii=False,indent=2))+'</pre><img src="SAE_steering_correction.png">'
    for e in examples:body+='<h2>'+html.escape(e['model_key']+' / '+e['world_id'])+'</h2><pre>'+html.escape(json.dumps(e,ensure_ascii=False,indent=2))+'</pre>'
    (out/'report.html').write_text(body,encoding='utf-8')
    with zipfile.ZipFile(out/'SAE_steering_results.zip','w',compression=zipfile.ZIP_DEFLATED)as z:
        for p in out.iterdir():
            if p.is_file()and p.suffix!='.zip':z.write(p,p.name)
        for name in('plan.json','candidates.json'):z.write(r/name,name)
        z.write(Path(__file__),'source/analyze.py');z.write(r/'worker.py','source/worker.py')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


def plot(out,models,metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,2,figsize=(13,8),constrained_layout=True)
    names=['best_single','best_multi','best_overall','raw_same_site','legacy_raw'];labels=['SAE single','SAE multi','SAE overall','Raw overall site','Prior raw policy']
    for a,key in zip(ax.flat,models):
        mm={r['condition']:r for r in metrics if r['model_key']==key};yy=[mm.get(n,{}).get('corrected_C_retained',0)/mm[n]['n']if n in mm and mm[n].get('n',0)else np.nan for n in names]
        a.bar(np.arange(5),yy,color=['#2563eb','#0891b2','#059669','#64748b','#9333ea']);a.set_xticks(np.arange(5),labels,rotation=20);a.set_ylim(0,1.1);a.set_title(key);a.set_ylabel('Trap corrected with control retained')
        for i,n in enumerate(names):
            if n in mm and mm[n].get('n',0):a.text(i,yy[i]+.02,f"{mm[n].get('corrected_C_retained',0)}/{mm[n]['n']}",ha='center')
        cf=mm.get('best_overall',{});cftext=f"Best SAE CF damage: {cf.get('CF_damaged',0)}/{cf.get('CF_baseline_correct_n',0)} baseline-correct CF"if cf.get('CF_baseline_correct_n',0)else'CF safety unavailable: no baseline-correct CF'
        a.text(.02,.98,cftext,transform=a.transAxes,va='top',fontsize=8)
    for a in list(ax.flat)[len(models):]:a.set_visible(False)
    fig.suptitle('SAE feature steering vs raw residual steering: frozen discovery policies')
    fig.savefig(out/'SAE_steering_correction.png',dpi=160);plt.close(fig)


if __name__=='__main__':main()
