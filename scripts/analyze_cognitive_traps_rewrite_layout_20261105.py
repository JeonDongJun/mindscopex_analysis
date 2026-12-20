"""Diagnostic-only existing layout/original probes for already frozen TSP features."""
from __future__ import annotations
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/cognitive_traps_rewrite_tsp_features_20261105'
LAYOUT=('paragraph_question_last','bullets_question_first','paragraph_question_last_wrapper')


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ratio(a,b):return (a-b)/(a+b) if a+b else 0.
def csv_write(p,rows):
    if not rows:return
    with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)));w.writeheader();w.writerows(rows)


def main():
    selected=read(OUT/'candidate_results.json')['candidates'];manifest={e['checkpoint_id']:e for e in read(OUT/'sae_completed.json')['checkpoints']}
    cases=read(ROOT/'experiments/assets/cognitive_traps_four_model_transfer_20261103/all.json')['cases'];lookup={(c['scenario_id'],c['rewrite_role']):c for c in cases}
    with (ROOT/'results/cognitive_traps_four_model_transfer_20261103/report/responses.csv').open(encoding='utf-8-sig',newline='') as f:behavior={(r['model_key'],r['case_id']):r for r in csv.DictReader(f)}
    cohorts=read(OUT/'cohorts.json')['models'];core_meta={};extra_meta={}
    for model in cohorts:
        core_meta[model]={c['case_id']:c['index'] for c in read(OUT/'runs'/model/'capture_metadata.json')['cases']}
        extra_meta[model]={c['case_id']:c['index'] for c in read(OUT/'runs'/model/'capture_extra_metadata.json')['cases']}
    with np.load(OUT/'selected_feature_activations.npz') as z:core=z['values']
    per_checkpoint=defaultdict(list)
    for r in selected:per_checkpoint[r['checkpoint_id']].append(r)
    layout_pairs=[];original_pairs=[];summaries=[]
    for checkpoint,features in per_checkpoint.items():
        e=manifest[checkpoint];name=next(n for n in e['artifacts'] if n.endswith('/extra_anchors.npz'));p=OUT/name;assert sha(p)==e['artifacts'][name]['sha256']
        with np.load(p) as z:inds=z['indices'];vals=z['values']
        assert inds.shape[:2]==(262,2)
        for feature in features:
            fid=feature['feature_id'];model=feature['model_key'];idx=feature['selection_index']
            a=np.where(inds==fid,vals,0).sum(-1);worlds=[w for w in cohorts[model] if w['strict_TSP'] and w['family']==feature['family']]
            member_layout=[]
            for w in worlds:
                wid=w['scenario_id'];cc=[float(core[idx,core_meta[model][w['case_ids'][role]],0]) for role in ('source_control','matched_control','candidate','wrapper_replication')]
                control_floor=min(cc[:2]);trap_ceiling=max(cc[2:])
                original=lookup[wid,'original_trap'];orig_b=behavior[model,original['case_id']];orig_a=float(a[extra_meta[model][original['case_id']],0])
                original_pairs.append({'selection_index':idx,'model':model,'family':feature['family'],'feature_namespace':feature['feature_namespace'],'scenario_id':wid,'analysis_split':w['analysis_split'],'source_control_coefficient':cc[0],'candidate_coefficient':cc[2],'fresh_original_trap_coefficient':orig_a,'fresh_original_outcome':orig_b['outcome'],'fresh_original_ratio':ratio(cc[0],orig_a),'source_candidate_ratio':ratio(cc[0],cc[2]),'rewritten_minus_fresh_original_ratio':ratio(cc[0],cc[2])-ratio(cc[0],orig_a),'fresh_original_question':original['question'],'fresh_original_response':orig_b['response']})
                for role in LAYOUT:
                    if (wid,role) not in lookup:continue
                    c=lookup[wid,role];b=behavior[model,c['case_id']];v=float(a[extra_meta[model][c['case_id']],0]);tol=1e-6*max(1.,abs(v),abs(trap_ceiling),abs(control_floor))
                    rec={'selection_index':idx,'model':model,'family':feature['family'],'feature_namespace':feature['feature_namespace'],'scenario_id':wid,'analysis_split':w['analysis_split'],'role':role,'question_position':'first' if role=='bullets_question_first' else 'last','coefficient':v,'control_floor_coefficient':control_floor,'trap_ceiling_coefficient':trap_ceiling,'above_trap_ceiling':v>trap_ceiling+tol,'at_or_above_control_floor':v>=control_floor-tol,'source_minus_variant_ratio':ratio(cc[0],v),'outcome':b['outcome'],'question':c['question'],'response':b['response'],'gold':b['gold'],'lure':b['lure']}
                    layout_pairs.append(rec);member_layout.append(rec)
            held=[p for p in member_layout if p['analysis_split']=='direction_check']
            def summarize(group,prefix):
                return {prefix+'instances':len(group),prefix+'worlds':len({p['scenario_id'] for p in group}),prefix+'correct':sum(p['outcome']=='correct' for p in group),prefix+'correct_without_above_trap_ceiling':sum(p['outcome']=='correct' and not p['above_trap_ceiling'] for p in group),prefix+'lure_at_or_above_control_floor':sum(p['outcome']=='lure' and p['at_or_above_control_floor'] for p in group)}
            row={k:feature[k] for k in ('selection_index','model_key','family','branch','feature_namespace','top_k','layer','feature_id','evidence_level')}
            row.update(summarize(member_layout,'all_'));row.update(summarize(held,'heldout_'));summaries.append(row)
    csv_write(OUT/'layout_diagnostics.csv',summaries);csv_write(OUT/'layout_pair_activations.csv',layout_pairs);csv_write(OUT/'fresh_original_contrast.csv',original_pairs)
    summary={'status':'diagnostic_only','candidate_selection_unchanged_sha256':sha(OUT/'feature_selection_frozen.json'),'candidate_rows':len(summaries),'layout_probe_rows':len(layout_pairs),'fresh_original_rows':len(original_pairs),'layout_instances_are_repeated_roles_not_independent_worlds':True,'metrics_did_not_select_or_replace_candidates':True}
    (OUT/'layout_diagnostic_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
