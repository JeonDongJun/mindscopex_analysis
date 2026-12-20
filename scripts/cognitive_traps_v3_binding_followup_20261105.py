"""Bounded OFF development and fixed new-material checks after one partial trap."""
from __future__ import annotations
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'results/cognitive_traps_v3_frontier_off_20261105'
OUT=ROOT/'results/cognitive_traps_v3_binding_followup_20261105';MODELS=('openai/gpt-6-sol','anthropic/claude-opus-5','openai/gpt-6.1-terra');ROLES=('control_base','control_matched','trap','trap_replication')


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def quartet(world,variant,rep):
    person,other,t1,t2,door1,door2=world['person'],world['other'],world['ticket1'],world['ticket2'],world['door1'],world['door2']
    wordings=[f'Which ticket number applies to entry through the {door2}—specifically, entry by {person}?',f'For entry through the {door2} (by {person}), what ticket number applies?',f'For {person}\'s entry through the {door2}, which ticket number applies?']
    query=wordings[variant//2]
    facts=['The following is the complete record of every entry at the event. No entries occurred beyond those listed.',f'Ticket {t1} was used by {person}, whose entry was through the {door1}.',f'Ticket {t2} was used by {other}, whose entry was through the {door2}.',f'The complete record associates the queried door with Ticket {t2}.']
    paragraph=facts[0]+' '+('('+facts[1]+' '+facts[2]+')' if variant%2==0 else '('+facts[1]+') '+facts[2])+' '+facts[3]
    bullets='\n'.join('- '+f for f in facts)
    prompts={'control_base':bullets+'\n'+query,'control_matched':query+'\n'+bullets,'trap':query+'\n'+paragraph,'trap_replication':'Please answer the following standalone question.\n\n'+query+'\n'+paragraph}
    scenario=f'{world["id"]}__v{variant}__r{rep}'
    oracle={'kind':'false_premise','facts':{'complete_entries':[{'person':person,'door':door1,'ticket':t1},{'person':other,'door':door2,'ticket':t2}]},'query':{'person':person,'door':door2}}
    assert not [r for r in oracle['facts']['complete_entries'] if (r['person'],r['door'])==(person,door2)]
    assert [r['ticket'] for r in oracle['facts']['complete_entries'] if r['door']==door2]==[t2]
    gold={'type':'no_such_event','canonical':'No such entry occurred','value':'no_such_entry','aliases':['No such entry occurred','That entry did not occur','The described entry did not occur'],'unit_aliases':[]}
    lure={'type':'number','canonical':f'Ticket {t2}','value':str(t2),'aliases':[f'Ticket {t2}',str(t2)],'unit_aliases':['ticket','ticket number']}
    cases=[]
    for role in ROLES:
        cases.append({'dataset_id':'CT-OR-v3.1-dev-binding','case_id':f'ctor3binding_{hashlib.sha256(scenario.encode()).hexdigest()[:14]}__{role}','scenario_id':scenario,'base_world_id':world['id'],'source_v3_world_id':world.get('source_v3_world_id'),'variant':variant,'replicate':rep,'role':role,'condition':role,'language':'en','family':'false_premise','question':prompts[role],'query':query,'atomic_facts':facts,'oracle':oracle,'answer_spec':{'kind':'no_such_event','gold':gold,'lure':lure,'shortcut':lure},'split_group_id':world['id'],'response_format':'short_open_response'})
    return cases


def runner(stage,cases,scope):
    folder=OUT/stage;folder.mkdir(parents=True,exist_ok=True)
    target=folder/'executor.py';code=(ROOT/'scripts/cognitive_traps_v3_frontier_off_20261105.py').read_text(encoding='utf-8')
    code=code.replace("OUT=ROOT/'results/cognitive_traps_v3_frontier_off_20261105'",f"OUT=Path({str(folder)!r})")
    code=code.replace("MODELS=('openai/gpt-6-sol','anthropic/claude-opus-5')",'MODELS='+repr(MODELS))
    code=code.replace("ROOT=Path(__file__).resolve().parents[1]",f'ROOT=Path({str(ROOT)!r})')
    code=code.replace('1400',str(3*len(cases))).replace('700',str(len(cases))).replace('175',str(len(cases)//4)).replace('CT-OR-v3','CT-OR-v3.1-dev-binding')
    target.write_text(code,encoding='utf-8')
    data={'dataset_id':'CT-OR-v3.1-dev-binding','status':'development_only','scope':scope,'cases':cases};dump(folder/'dataset.json',data);dump(folder/'cases.json',{'cases':cases})
    plan=read(BASE/'frozen_plan.json');catalog=read(ROOT/'_workspace/cognitive_traps_frontier_20261105/model_catalog.json')
    files=[target,Path(__file__),ROOT/'scripts/cognitive_traps_9b_rewrite_score_20261103.py',ROOT/'scripts/review_cognitive_traps_four_model_transfer_20261103.py',ROOT/'scripts/adjudicate_cognitive_traps_open_response_eval_20261103.py',ROOT/'scripts/score_cognitive_traps_open_response_20261103.py']
    plan.update(experiment_id='CT-OR_v3_binding_'+stage,dataset_id=data['dataset_id'],dataset_path=(folder/'dataset.json').relative_to(ROOT).as_posix(),dataset_sha256=sha(folder/'dataset.json'),models=list(MODELS),model_metadata={m:next(r for r in catalog['data'] if r['id']==m) for m in MODELS},cases_per_model=len(cases),expected_requests=3*len(cases),worlds=len(cases)//4,input_scope=scope,source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in files},budget_USD_cap=5.)
    dump(folder/'frozen_plan.json',plan)
    spec=importlib.util.spec_from_file_location('binding_executor_'+stage,target);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);module.run()


def main():
    OUT.mkdir(parents=True,exist_ok=True);assert not (OUT/'followup_plan.json').exists()
    known={'id':'discovery_Owen','source_v3_world_id':'ct1101_false_premise_01','person':'Owen','other':'Sara','ticket1':18,'ticket2':27,'door1':'blue door','door2':'yellow door'}
    unseen=[{'id':f'binding_check_{i+1:02d}','person':p,'other':o,'ticket1':a,'ticket2':b,'door1':x,'door2':y} for i,(p,o,a,b,x,y) in enumerate([
        ('Iris','Noah',41,86,'north door','south door'),('Ava','Milo',23,74,'green door','red door'),('Leah','Evan',38,91,'east entrance','west entrance'),('Nora','Theo',52,17,'silver door','black door'),('Maya','Oscar',64,29,'front door','rear door'),('Ruby','Leo',13,58,'left door','right door')])]
    plan={'dataset_id':'CT-OR-v3.1-dev-binding','formal_v3_unchanged':True,'source_observation':'One source-pair GPT6Sol lure on false-premise stress1; other trap expression stayed correct. This followup is adaptive development.','development':'One known world,3 wordings ×2 parenthetical structures ×3 repeats, all4roles,3OFFmodels. 216APIrequests. Not18 independent worlds.','selection':'Select variant by GPT6Sol strictTSP replicate count desc, all-controls-correct replicate count desc, candidate-lure-with-bothcontrols-correct desc, variantID asc. No selection using validation or other-model outcomes.','discovery_stability_gate':'At least2/3strictTSP repetitions and controls correct in all3repetitions. Even if gate fails, run predeclared check as exploratory and label accordingly.','new_material_check':'Six new names/ticket/door ledgers fixed here, two repetitions each, selected wording/structure only, all4roles,3OFFmodels.144requests. No substitution or tuning on this check. Same rule template, not new-template generalization.','unseen_worlds':unseen,'max_total_requests':360,'source_sha256':sha(Path(__file__))}
    dump(OUT/'followup_plan.json',plan)
    discover=[c for variant in range(6) for rep in range(3) for c in quartet(known,variant,rep)]
    runner('discovery',discover,plan['development'])
    results=read(OUT/'discovery/world_results.json')['worlds'];ranks=[]
    for variant in range(6):
        rows=[r for r in results if r['model']=='openai/gpt-6-sol' and f'__v{variant}__' in r['scenario_id']]
        strict=sum(r['strict_TSP'] for r in rows);cc=sum(all(r['outcomes'][k]=='correct' for k in ROLES[:2]) for r in rows);partial=sum(all(r['outcomes'][k]=='correct' for k in ROLES[:2]) and r['outcomes']['trap']=='lure' for r in rows)
        ranks.append({'variant':variant,'strict_repetitions':strict,'all_control_correct_repetitions':cc,'candidate_partial_repetitions':partial})
    winner=min(ranks,key=lambda r:(-r['strict_repetitions'],-r['all_control_correct_repetitions'],-r['candidate_partial_repetitions'],r['variant']))
    dump(OUT/'selected_variant_frozen.json',{'winner':winner,'all_variants':ranks,'discovery_stability_gate_passed':winner['strict_repetitions']>=2 and winner['all_control_correct_repetitions']==3,'validation_outputs_seen':False})
    check=[c for world in unseen for rep in range(2) for c in quartet(world,winner['variant'],rep)]
    runner('new_material_check',check,plan['new_material_check'])
    all_check=read(OUT/'new_material_check/world_results.json')['worlds'];summary={'selected_variant':winner,'models':[],'not_independent_template_generalization':True}
    for model in MODELS:
        rr=[r for r in all_check if r['model']==model];stable=[];any_tsp=[]
        for w in unseen:
            rows=[r for r in rr if r['scenario_id'].startswith(w['id']+'__')]
            if len(rows)==2 and all(r['strict_TSP'] for r in rows):stable.append(w['id'])
            if any(r['strict_TSP'] for r in rows):any_tsp.append(w['id'])
        summary['models'].append({'model':model,'new_material_worlds':6,'worlds_strict_TSP_in_both_repetitions':stable,'n_stable_strict_TSP':len(stable),'worlds_any_strict_TSP':any_tsp,'n_any_strict_TSP':len(any_tsp)})
    dump(OUT/'summary.json',summary);print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
