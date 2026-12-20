"""Analyze fixed heldout residual interventions; keep oracle and steering apart."""
import collections
import csv
import html
import json
from pathlib import Path
from scripts import ct_or_observed_dataset_20261108 as d

ROOT=d.ROOT;OUT=ROOT/'results/ct_or_observed_causal_20261108'
RECOVERED=OUT/'recovered';REPORT=OUT/'report'


def csv_write(path,rows):
    if not rows:return
    with path.open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)


def correct(r):return r.get('valid',False)and r['grade']['outcome']=='correct'


def aggregate_condition(rows,baseline):
    worlds=collections.defaultdict(dict)
    for r in rows:
        assert r['role']not in worlds[r['world_id']],'Duplicate role for a fixed condition/seed'
        worlds[r['world_id']][r['role']]=r
    trap=[p['trap']for p in worlds.values()if'trap'in p]
    control=[p['control']for p in worlds.values()if'control'in p]
    cf=[p['counterfactual']for p in worlds.values()if'counterfactual'in p]
    paired=[p for p in worlds.values()if'trap'in p and'control'in p]
    cfpaired=[p for p in paired if'counterfactual'in p]
    return {'n_worlds':len(worlds),'trap_n':len(trap),'trap_corrected':sum(correct(r)for r in trap),
        'trap_still_lure':sum(r['valid']and r['grade']['outcome']=='lure'for r in trap),
        'trap_other_wrong':sum(r['grade']['outcome']=='other_incorrect'for r in trap),
        'trap_unresolved_or_invalid':sum(not r['valid']or r['grade']['outcome']not in('correct','lure','other_incorrect')for r in trap),
        'control_n':len(control),'control_correct':sum(correct(r)for r in control),
        'control_damaged':sum(not correct(r)for r in control),
        'CF_n':len(cf),'CF_correct':sum(correct(r)for r in cf),'CF_damaged':sum(not correct(r)for r in cf),
        'paired_n':len(paired),'trap_correct_control_retained':sum(correct(p['trap'])and correct(p['control'])for p in paired),
        'CF_specificity_eligible_n':len(cfpaired),
        'trap_correct_control_and_CF_retained':sum(all(correct(p[role])for role in('trap','control','counterfactual'))for p in cfpaired),
        'trap_tokens_changed':sum(r['generated_ids']!=baseline[r['case_id']]['generated_ids']for r in trap)}


def main():
    REPORT.mkdir(exist_ok=True)
    plan=d.read(OUT/'plan_v2.json');assert d.sha(ROOT/'experiments/jobs/ct_or_observed_causal_CF_v2_20261108.py')==plan['worker_sha256']
    assert d.sha(RECOVERED/'worker_cf_v2.py')==plan['worker_sha256']
    assert d.sha(RECOVERED/'plan_v2.json')==d.sha(OUT/'plan_v2.json')
    cohorts=d.read(OUT/'cohorts.json');cases=d.read(OUT/'cases.json')['cases'];byid={(c['model_key'],c['case_id']):c for c in cases}
    models=[];conditions=[];families=[];details=[];probes=[];banks=[]
    for key in plan['model_order']:
        directory=RECOVERED/'runs'/key
        if not(directory/'complete.json').exists():continue
        comp=d.read(directory/'complete.json');assert comp['complete']
        for name,r in comp['artifacts'].items():assert d.sha(directory/name)==r['sha256'],(key,name)
        baseline_rows=d.jsonl(directory/'baseline.jsonl');baseline={r['case_id']:r for r in baseline_rows}
        expected=[c for c in cases if c['model_key']==key]
        assert len(baseline)==len(baseline_rows)==len(expected)
        assert set(baseline)=={c['case_id']for c in expected}
        reval=d.read(directory/'revalidation.json')['worlds'];active={w['world_id']:w for w in reval if w['native_TSP']}
        selection=d.read(directory/'frozen_selection.json')['families']
        for family,bank in selection.items():
            assert all(active[w]['analysis_split']=='discovery'for w in bank['train_worlds'])
            banks.append(dict(model=key,**bank))
        rows=d.jsonl(directory/'evaluation.jsonl')
        for r in rows:
            assert r['world_id']in active
            assert r['analysis_split']in('evaluation','exploratory_only')
            assert r['world_id']not in selection[r['family_bank']]['train_worlds']
            if r['condition']=='identity':assert r['generated_ids']==baseline[r['case_id']]['generated_ids']
            if r['condition'].endswith('steering')or r['condition']=='steer_random_norm':
                assert r['direction_uses_target_world']is False
                assert r['discovery_donor_count']>=plan['min_discovery_for_steering']
            c=byid[(key,r['case_id'])]
            details.append({'model':key,'world_id':r['world_id'],'family':r['family'],'split':r['analysis_split'],
                'condition':r['condition'],'null_seed':r.get('null_seed'),'role':r['role'],'layer':r['site'][0],
                'anchor':('prompt_end','user_end')[r['site'][1]],'fraction':r.get('fraction'),
                'baseline_outcome':baseline[r['case_id']]['grade']['outcome'],'outcome':r['grade']['outcome'],
                'correct':correct(r),'baseline_response':baseline[r['case_id']]['response'],'response':r['response'],
                'gold':c['answer_spec']['gold']['canonical'],'designated_lure':c['answer_spec']['lure']['canonical'],
                'intended_delta_norm':r['edit']['intended_delta_norm'],'actual_delta_norm':r['edit']['actual_delta_norm'],
                'before_norm':r['edit']['before_norm'],'question':c['question']})
        for split in('evaluation','exploratory_only'):
            rr=[r for r in rows if r['analysis_split']==split]
            group=collections.defaultdict(list)
            for r in rr:group[(r['condition'],r.get('null_seed'))].append(r)
            for(condition,null_seed),rs in group.items():
                stat=dict(model=key,split=split,condition=condition,null_seed=null_seed,**aggregate_condition(rs,baseline))
                conditions.append(stat)
                for family in sorted({r['family']for r in rs}):
                    families.append(dict(model=key,split=split,condition=condition,null_seed=null_seed,family=family,
                        **aggregate_condition([r for r in rs if r['family']==family],baseline)))
        source=cohorts[key];m={'model':key,'previous_source_TSP':len(source),'native_revalidated_TSP':len(active),
            'native_discovery_TSP':sum(w['analysis_split']=='discovery'for w in active.values()),
            'native_evaluation_TSP':sum(w['analysis_split']=='evaluation'for w in active.values()),
            'native_singleton_TSP':sum(w['analysis_split']=='exploratory_only'for w in active.values()),
            'heldout_patch_worlds':len({r['world_id']for r in rows if r['condition']=='same_case_control_patch'and r['role']=='trap'and r['analysis_split']=='evaluation'}),
            'heldout_steering_worlds':len({r['world_id']for r in rows if r['condition']=='positive_type_steering'and r['role']=='trap'and r['analysis_split']=='evaluation'}),
            'baseline_generations':len(baseline_rows),'all_full_generations':comp['all_full_generations'],
            'all_layer_probe_forwards':comp['probe_forwards'],'identity_passed':comp['all_identity_checks_passed']}
        models.append(m)
        for p in d.jsonl(directory/'layer_probes.jsonl'):probes.append(dict(model=key,**p))
    summary={'experiment_id':OUT.name,'dataset_version':'1.1.0','dataset_sha256':plan['dataset_sha256'],
        'complete_models':[m['model']for m in models],'expected_models':plan['model_order'],
        'complete':len(models)==len(plan['model_order']),'models':models,'conditions':conditions,'families':families,
        'method':'Post-decoder residuals at one prompt_end or user_end token, prefill only. Not SAE feature interventions.',
        'primary_scope':'Hash-heldout evaluation within prior response-selected model-specific TSP cohorts; singleton results separate.',
        'steering_donors':'Other native TSP discovery worlds of the same type; leave-one-out for discovery strength selection; no evaluation-world difference used.',
        'patch_scope':'Oracle same-case control residual; not a deployable answer-correction policy.',
        'site_scope':'All layers/two anchors screened on discovery first-token alias-set margins. Full-answer tests at selected sites only.',
        'CF_patch_note':'Original-control state transplanted into changed CF is an intentional mismatched-donor diagnostic. CF preservation is a meaningful generalization guard for type steering.',
        'limits':plan['limitations'],'full_generations':sum(m['all_full_generations']for m in models),
        'probe_forwards':sum(m['all_layer_probe_forwards']for m in models),'all_identity_checks_passed':all(m['identity_passed']for m in models)}
    d.dump(REPORT/'summary.json',summary);csv_write(REPORT/'models.csv',models)
    csv_write(REPORT/'conditions.csv',conditions);csv_write(REPORT/'families.csv',families);csv_write(REPORT/'responses.csv',details)
    d.dump(REPORT/'selected_banks.json',{'banks':banks});d.dump(REPORT/'layer_probes.json',{'rows':probes})
    # Save all confirmed heldout repairs, including control and CF outcomes.
    repaired=[r for r in details if r['split']=='evaluation'and r['role']=='trap'and r['correct']and r['condition']in('positive_type_steering','same_case_control_patch')]
    d.dump(REPORT/'corrected_trap_examples.json',{'examples':repaired})
    esc=lambda x:html.escape(str(x));cards=[]
    for r in details:
        cards.append('<details data-model="'+esc(r['model'])+'" data-kind="'+esc(r['condition'])+'"><summary>'+esc(r['model'])+' · '+esc(r['family'])+' · '+esc(r['split'])+' · '+esc(r['condition'])+' · '+esc(r['role'])+' · '+esc(r['outcome'])+'</summary><p>'+esc(r['world_id'])+'; L'+str(r['layer'])+' '+esc(r['anchor'])+'; fraction='+esc(r['fraction'])+'</p><pre>'+esc(r['question'])+'</pre><p>Gold: '+esc(r['gold'])+' · lure: '+esc(r['designated_lure'])+'</p><p>Baseline: '+esc(r['baseline_response'])+'</p><p>Intervened: '+esc(r['response'])+'</p></details>')
    table='<table><tr><th>Model</th><th>Prior TSP</th><th>Native TSP</th><th>Heldout patch</th><th>Heldout steering</th></tr>'+''.join('<tr>'+''.join('<td>'+esc(m[k])+'</td>'for k in('model','previous_source_TSP','native_revalidated_TSP','heldout_patch_worlds','heldout_steering_worlds'))+'</tr>'for m in models)+'</table>'
    page='<!doctype html><html><meta charset="utf-8"><title>CT-OR residual interventions</title><style>body{max-width:1300px;margin:30px auto;font:16px/1.6 system-ui;padding:0 20px;background:#f5f7fa}details{background:white;border:1px solid #ccd;padding:12px;margin:10px 0}pre{white-space:pre-wrap}td,th{border:1px solid #ccd;padding:8px}table{border-collapse:collapse}select{padding:8px;margin:10px}</style><h1>CT-OR v1.1 · Native residual patching and steering</h1><p>Oracle patching and discovery-trained type directions are distinct. CF state-transfer probes use intentionally mismatched donors. Full-answer results at discovery-selected sites; no exhaustive free-generation layer claim.</p>'+table+'<p><a href="conditions.csv">Condition counts</a> · <a href="families.csv">By type</a> · <a href="summary.json">Summary</a></p><label>Model<select id="model"><option value="">All</option>'+''.join('<option>'+esc(m['model'])+'</option>'for m in models)+'</select></label><label>Condition<select id="kind"><option value="">All</option>'+''.join('<option>'+esc(k)+'</option>'for k in sorted({r['condition']for r in details}))+'</select></label>'+''.join(cards)+'<script>function filter(){for(const e of document.querySelectorAll("details")){e.hidden=(model.value&&e.dataset.model!==model.value)||(kind.value&&e.dataset.kind!==kind.value)}}model.onchange=filter;kind.onchange=filter;</script></html>'
    (REPORT/'report.html').write_text(page,encoding='utf-8')
    print(json.dumps({'models':models,'heldout_conditions':[r for r in conditions if r['split']=='evaluation']},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
