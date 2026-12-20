"""Root independent pairing/coverage review and scientific result figure."""
from __future__ import annotations
import collections
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'results/ct_or_clear_v02_20261114'
DATA = ROOT/'experiments/assets/ct_or_clear_v02_20261114/dataset.json'
MODELS = ['openai/gpt-6.1-terra','openai/gpt-6-luna','deepseek/deepseek-v4-pro-0813']
LABELS = {'sum_difference':'Sum and difference','work_rate':'Parallel work rate',
          'sequential_percentage':'Sequential percentages','denominator_switch':'Denominator selection',
          'base_rate':'Inverse conditional / base rate','irrelevant_number':'Irrelevant quantities',
          'state_tracking':'State updates','reported_claim':'Source binding',
          'rule_violation_search':'Conditional-rule checks','finite_set_scope':'Finite-set scope',
          'category_binding':'Category / content conflict',
          'presupposition_entity_substitution':'Entity-event binding'}


def load(p):
    return json.loads(p.read_text(encoding='utf-8'))


def valid(row):
    e = row.get('off_evidence',{})
    return row.get('status')=='ok' and e.get('reasoning_tokens')==0 and not e.get('trace_fields') and not e.get('visible_thinking_tags')


def outcome(row):
    return row.get('grade',{}).get('outcome') if valid(row) else 'not_evaluable'


def main():
    bank = load(DATA)
    worlds = {w['world_id']:w for w in bank['worlds']}
    cases = {c['case_id']:c for c in bank['cases']}
    plan = load(BASE/'run_plan.json')
    assert hashlib.sha256(DATA.read_bytes()).hexdigest()==plan['dataset_sha256']
    rows = []
    expected = 0
    incomplete = []
    for stage in sorted(BASE.glob('stage_*')):
        if not (stage/'jobs.json').exists():
            continue
        jobs = load(stage/'jobs.json')['jobs']
        expected += len(jobs)
        rr = [json.loads(line) for line in (stage/'responses.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()] if (stage/'responses.jsonl').exists() else []
        assert len({r['job_id'] for r in rr})==len(rr)
        if len(rr)!=len(jobs):
            incomplete.append({'stage':stage.name,'expected':len(jobs),'saved':len(rr)})
        for r in rr:
            assert r['world_id'] in worlds and r['case_id'] in cases
            assert worlds[r['world_id']]['partition']=='discovery', 'Untouched template was queried'
            assert cases[r['case_id']]['world_id']==r['world_id']
            rows.append(dict(r,stage=stage.name))
    assert len({r['job_id'] for r in rows})==len(rows)
    paired = collections.defaultdict(dict)
    for r in rows:
        if r['role'] in ['control','trap']:
            key=(r['model'],r['world_id'],r.get('variant'),r.get('replicate',0))
            assert r['role'] not in paired[key]
            paired[key][r['role']]=r
    hits=[]
    repeats=[]
    for key, roles in sorted(paired.items()):
        model, wid, variant, rep=key
        if set(roles)!= {'control','trap'}:
            continue
        result={'model':model,'world_id':wid,'family':worlds[wid]['family'],'variant':variant,'replicate':rep,
                'control_outcome':outcome(roles['control']),'trap_outcome':outcome(roles['trap']),
                'TSP':outcome(roles['control'])=='correct' and outcome(roles['trap'])=='lure',
                'evidence_job_ids':[roles['control']['job_id'],roles['trap']['job_id']]}
        if rep:
            repeats.append(result)
        elif result['TSP']:
            hits.append(result)
    selected_worlds={h['world_id'] for h in hits}
    any_lure_worlds={r['world_id'] for r in rows if r['role']=='trap' and not r.get('replicate',0) and outcome(r)=='lure'}
    matched_table=[]
    for family in bank['families']:
        row={'family':family,'candidate_worlds':sum(w['family']==family for w in worlds.values()),
             'discovery_worlds':sum(w['family']==family and w['partition']=='discovery' for w in worlds.values()),
             'observed_TSP_worlds':len({h['world_id'] for h in hits if h['family']==family})}
        for model in MODELS:
            row[model]=len({h['world_id'] for h in hits if h['family']==family and h['model']==model})
        matched_table.append(row)
    published = load(BASE/'report/observed_tsp_view.json')
    assert {w['world_id'] for w in published['worlds']}==selected_worlds
    summary={'complete':not incomplete,'stage_requests_expected':expected,'responses':len(rows),'incomplete_stages':incomplete,
             'dataset_sha256':plan['dataset_sha256'],'all_saved_responses_OFF_verified':all(valid(r) for r in rows),
             'unqueried_template_worlds':sum(w['partition']=='unqueried_template' for w in worlds.values()),
             'unqueried_template_API_responses':0,'TSP_unique_worlds':len(selected_worlds),
             'any_lure_unique_worlds':len(any_lure_worlds),'by_family':matched_table,'first_observations':hits,
             'confirmation_pairs':repeats,
             'confirmation_worlds_TSP_at_least_once':len({r['world_id'] for r in repeats if r['TSP']}),
             'confirmation_worlds_TSP_both_pairs':len({wid for wid in selected_worlds if len(rr:=[r for r in repeats if r['world_id']==wid])==2 and all(r['TSP'] for r in rr)}),
             'interpretation':'Strict stored grade + matched same model/world/variant/replicate C/T. Auxiliary rounding audit is separate. All three models were used for adaptive search; no model-holdout claim.'}
    (BASE/'root_review_final.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    matrix=np.array([[r[m] for m in MODELS] for r in matched_table])
    fig,ax=plt.subplots(figsize=(8.4,6.2))
    im=ax.imshow(matrix,cmap='Blues',vmin=0,vmax=max(1,int(matrix.max())),aspect='auto')
    ax.set_xticks(range(3),['GPT-6.1 Terra','GPT-6 Luna','DeepSeek V4 Pro'])
    ax.set_yticks(range(len(matched_table)),[LABELS[r['family']] for r in matched_table])
    for y in range(matrix.shape[0]):
        for x in range(matrix.shape[1]):
            ax.text(x,y,str(matrix[y,x]),ha='center',va='center',color='white' if matrix[y,x]>max(1,matrix.max())*.6 else 'black')
    ax.set_title('CT-OR Clear: observed Trap-Sensitive Pair situations\n8 discovery worlds/type; up to 3 prescribed surface forms',fontsize=11)
    cbar=fig.colorbar(im,ax=ax,shrink=.65,label='Unique worlds per model and type')
    cbar.set_ticks(range(max(1,int(matrix.max()))+1))
    fig.text(.5,.015,'C correct + T designated lure; adaptive curation, not population failure rates.\n48 template worlds remain unqueried. DeepSeek route uses FP8.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.065,1,1))
    fig.savefig(BASE/'report/CT_OR_Clear_observed_TSP.png',dpi=180)
    plt.close(fig)
    print(json.dumps({k:v for k,v in summary.items() if k not in ['by_family','first_observations','confirmation_pairs']},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
