"""Prepare a separately versioned chronological control for eight excluded worlds.

Does not edit the frozen source or main adaptive candidate bank. Correct fresh
control responses are a prerequisite for promoting any of these worlds into a
separate rescue experiment; this script never grants eligibility by itself.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'experiments/assets/ct_or_clear_v03_20261115/dataset.json'
MAIN = ROOT/'experiments/assets/ct_or_clear_adaptive_20261115/candidates.json'
ELIGIBILITY = ROOT/'results/ct_or_clear_adaptive_20261115/eligibility.json'
OUT = ROOT/'experiments/assets/ct_or_clear_adaptive_20261115/control_rescue_candidates.json'
SOURCE_SHA = '07e241427bd467cae8f2c0047643cfc51cf427e1e57757ca9de07ab0fbf05f93'


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    source_raw, main_raw = SOURCE.read_bytes(), MAIN.read_bytes()
    assert sha(source_raw)==SOURCE_SHA
    bank=json.loads(source_raw)
    main_bank=json.loads(main_raw)
    eligibility=json.loads(ELIGIBILITY.read_text(encoding='utf-8'))
    excluded={e['world_id']:e for e in eligibility['worlds'] if e['status']=='no_original_control_correct'}
    assert len(excluded)==8
    controls={c['world_id']:c for c in bank['cases'] if c['variant']==0 and c['role']=='control'}
    by_world={w['world_id']:w for w in bank['worlds']}
    rescues=[]
    rescue_traps=[]
    for world_id in excluded:
        w=by_world[world_id]
        assert w['family']=='state_tracking'
        assert sorted(w['fact_roles']) in (['event_1','event_2','initial_state'],)
        order=sorted(range(len(w['facts'])),key=lambda i:0 if w['fact_roles'][i]=='initial_state' else int(w['fact_roles'][i].split('_')[-1]))
        q=' '.join(w['facts'][i] for i in order)+'\n'+w['query']
        original=controls[world_id]
        assert q!=original['question']
        cid=f'{world_id}__chronological_control_rescue_v1'
        spans=[]
        start=0
        for i in order:
            fact=w['facts'][i]
            assert q[start:start+len(fact)]==fact
            spans.append({'source_fact_index':i,'fact_role':w['fact_roles'][i],
                          'start':start,'end':start+len(fact),'source_fact':fact,'rendered_fact':fact})
            start+=len(fact)+1
        c={
            'case_id':cid,'candidate_id':cid,'world_id':world_id,'family':w['family'],
            'role':'control','revision':1,'question':q,'answer_spec':copy.deepcopy(w['answer_spec']),
            'control_edited':True,'control_version':'chronological-rescue-v1',
            'eligibility_status':'requires_fresh_valid_correct_same_model_control',
            'source_control_case_id':original['case_id'],
            'source_control_question':original['question'],
            'source_control_sha256':sha(original['question'].encode()),
            'fact_order':order,'fact_spans':spans,
            'query_span':{'start':len(q)-len(w['query']),'end':len(q)},
            'semantic_audit':{'operation':'state_program','change':'chronological_order_only',
                              'each_source_fact_once':True,'fact_text_byte_identical':True,
                              'query_byte_identical':True,'gold_lure_identical':True,
                              'derived_state_or_answer_inserted':False,'human_reviewed':False},
            'source_partition':w['partition'],'partition':'separate_control_rescue_development',
            'template_group_id':w['template_group_id'],'context_family_id':w['context_family_id'],
        }
        rescues.append(c)
        for candidate in [c for c in main_bank['candidates'] if c['world_id']==world_id]:
            trap=copy.deepcopy(candidate)
            trap['candidate_id']=f"{world_id}__rescue_adaptive_r{trap['revision']}_trap"
            trap['case_id']=trap['candidate_id']
            trap['source_control_case_id']=cid
            trap['source_original_control_case_id']=original['case_id']
            trap['source_control_sha256']=sha(q.encode())
            trap['control_edited']=True
            trap['control_version']='chronological-rescue-v1'
            trap['eligibility_status']='requires_fresh_valid_correct_same_model_control'
            trap['partition']='separate_control_rescue_development'
            trap['semantic_audit']['control_byte_identical']=False
            trap['semantic_audit']['control_only_reordered']=True
            rescue_traps.append(trap)
    result={
        'name':'CT-OR Clear separate chronological control-rescue candidates',
        'date':'2026-11-15','status':'candidates_only_not_eligible_until_fresh_control_correct',
        'source_dataset_sha256':SOURCE_SHA,'source_main_candidate_bank_sha256':sha(main_raw),
        'eligibility_sha256':sha(ELIGIBILITY.read_bytes()),
        'separate_from_original_Ccorrect_694':True,
        'policy':'Test fresh chronological controls first. Only that same model with a valid correct fresh response can subsequently supply a rescue TSP. Keep control_edited=true and distinguish original-Ccorrect from control-rescue cohorts.',
        'worlds':[copy.deepcopy(by_world[x]) for x in excluded],
        'controls':rescues,'candidates':rescue_traps,
        'counts':{'worlds':8,'controls':8,'candidate_traps':24},
    }
    OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    assert sha(SOURCE.read_bytes())==SOURCE_SHA
    assert sha(MAIN.read_bytes())==sha(main_raw)
    print(json.dumps({'path':str(OUT.relative_to(ROOT)),'sha256':sha(OUT.read_bytes()),'counts':result['counts'],'main_bank_unchanged':True}))


if __name__=='__main__':
    main()
