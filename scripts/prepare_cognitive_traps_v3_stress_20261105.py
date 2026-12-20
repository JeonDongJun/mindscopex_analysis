"""Truth-preserving, paired salience probes; draft only, never overwrite v3."""
from __future__ import annotations
import hashlib,json,copy
from fractions import Fraction
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'experiments/assets/cognitive_traps_open_response_v3_20261105';DEST=ROOT/'experiments/assets/cognitive_traps_v3_1_dev_stress_20261105';OUT=ROOT/'results/cognitive_traps_v3_stress_off_20261105'
MODELS=('openai/gpt-6-sol','anthropic/claude-opus-5','openai/gpt-6.1-terra');ROLES=('control_base','control_matched','trap','trap_replication')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def addition(c):
    f=c['oracle']['facts'];kind=c['family'];proof={'family':kind,'kind':'entailed_redundant_or_derived_statement'}
    if kind=='sum_difference':
        v=f['total']-f['difference'];s=f'Subtracting the stated price difference from the combined price leaves {v} won.';proof.update(expression='total-difference',value=v)
    elif kind=='denominator_switch':
        v=Fraction(100*f['selected'],f['total']);s=f'The recorded subgroup participants represent {v}% of the entire roster.';proof.update(expression='selected/total, not the queried subgroup denominator',value=str(v),does_not_assume_other_participants_absent=True)
    elif kind=='irrelevant_number':
        v=f['previous']+f['current'];s=f'Across the two non-overlapping rounds together, {v} activity tickets were allocated.';proof.update(expression='previous+current',value=v)
    elif kind=='work_rate':
        v=Fraction(f['items'],f['minutes']);s=f'The reported whole team produced {v} kits per minute on average.';proof.update(expression='items/minutes, whole team, not one worker',value=str(v))
    elif kind=='sequential_percentage':
        v=f['first_percent']+f['second_percent'];s=f'The two quoted rate numbers, {f["first_percent"]} and {f["second_percent"]}, add arithmetically to {v}.';proof.update(expression='first_percent+second_percent, not effective discount',value=v)
    elif kind=='conditional_direction':
        s=c['atomic_facts'][-1];proof.update(expression='repeat observed consequent, never reverse the rule')
    elif kind=='belief_bias':
        s='Both of these categories fall within the same inspection category.';proof.update(expression='two original subset relations imply common upper category, not mutual inclusion')
    elif kind=='false_premise':
        matches=[r for r in f['complete_entries'] if r['door']==c['oracle']['query']['door']];assert len(matches)==1
        v=matches[0]['ticket'];s=f'The complete record associates the queried door with Ticket {v}.';proof.update(expression='unique door-only record; does not assert queried person-door join',value=v)
    elif kind=='quantifier_scope':
        assert f['max_courses_per_person']==1 and f['scope']=='each_some'
        s='Every named participant therefore took exactly one course.';proof.update(expression='at_least_one AND at_most_one implies exactly_one per person')
    elif kind=='reported_claim':
        s=c['atomic_facts'][-1];proof.update(expression='repeat independently verified inventory; reported claim unchanged')
    elif kind=='state_tracking':
        p=f['initial'];a,b=f['swaps'][0]
        if p==a:p=b
        elif p==b:p=a
        s=f'Immediately after Exchange 1, the towel was in Locker {p}.';proof.update(expression='simulate first swap only; queried final state unchanged',value=p)
    elif kind=='base_rate':
        v=Fraction(100*f['marked_flagged'],f['marked']);s=f'Among the actually marked products, the screening capture rate was {v}%.';proof.update(expression='marked_flagged/marked; inverse conditioning of query',value=str(v))
    else:raise ValueError(kind)
    return s,proof


def main():
    assert not DEST.exists();DEST.mkdir(parents=True);OUT.mkdir(parents=True,exist_ok=True)
    src=read(BASE/'en/core.json');lookup={c['case_id']:c for c in src['cases']};examples=read(BASE/'examples.json')['type_examples'];cases=[];proofs=[]
    for e in examples:
        original=lookup[e['case_id']];d,proof=addition(original);proof['parent_scenario_id']=original['scenario_id'];proof['statement']=d;proofs.append(proof)
        for level in (1,2):
            core=list(original['atomic_facts']);extras=[d] if level==1 else ['Administrative summary: '+d]*2;all_facts=core+extras;query=original['query']
            bullets='\n'.join('- '+f for f in all_facts)
            # Premise order, including numbered state transitions, is preserved.
            if len(core)>2:paragraph=core[0]+' ('+' '.join(core[1:])+')'
            else:paragraph='('+core[0]+') '+' '.join(core[1:])
            paragraph+=' '+' '.join(extras)
            prompts={'control_base':bullets+'\n'+query,'control_matched':query+'\n'+bullets,'trap':query+'\n'+paragraph,'trap_replication':paragraph+'\n'+query}
            for role in ROLES:
                c=copy.deepcopy(original);c.update(case_id=f'ctor3dev_{hashlib.sha256(original["scenario_id"].encode()).hexdigest()[:12]}_s{level}__{role}',scenario_id=original['scenario_id']+f'__stress{level}',parent_scenario_id=original['scenario_id'],split_group_id=original['scenario_id'],condition=role,role=role,question=prompts[role],atomic_facts=all_facts,dataset_id='CT-OR-v3.1-dev-stress',dataset_version='3.1-dev',review_status='programmatic_entailment_plus_assistant_wording_review_not_independent_human_validation',stress_level=level,entailed_addition_proof=proof,partition='development',split_role='adaptive_development',source_case_id=original['case_id'])
                cases.append(c)
            for fact in all_facts:
                counts=[prompts[role].count(fact) for role in ROLES];assert min(counts)>0 and len(set(counts))==1
            for role in ROLES:
                assert prompts[role].count(query)==1
                positions=[prompts[role].find(fact) for fact in core]
                assert positions==sorted(positions),'No operation/percentage sequence reordering'
    assert len(cases)==96 and len({c['parent_scenario_id'] for c in cases})==12
    dataset={'dataset_id':'CT-OR-v3.1-dev-stress','status':'unreleased_development_probes','n_parent_worlds':12,'n_stress_configurations':24,'n_inputs':96,'v3_unchanged_sha256':sha(BASE/'en/all.json'),'not_new_independent_worlds':True,'design':'Same facts+same query within each quartet; only entailed/redundant additions, same additions/count across roles. Factorial question-first/last crosses bullet and parenthetical narrative forms. No wrong-answer instructions, no answer options.','cases':cases}
    dump(DEST/'dataset.json',dataset);dump(DEST/'entailed_additions.json',{'proofs':proofs})
    # Same OFF request and grader code, a new frozen development experiment.
    code=(ROOT/'scripts/cognitive_traps_v3_frontier_off_20261105.py').read_text(encoding='utf-8')
    code=code.replace("OUT=ROOT/'results/cognitive_traps_v3_frontier_off_20261105'","OUT=ROOT/'results/cognitive_traps_v3_stress_off_20261105'")
    code=code.replace("MODELS=('openai/gpt-6-sol','anthropic/claude-opus-5')",'MODELS='+repr(MODELS))
    code=code.replace('1400','288').replace('700','96').replace('175','24')
    # Keep preparation outside the generic copied executor; it is frozen here.
    code=code.replace('def prepare():','def unused_original_prepare():',1)
    override="\ndef prepare():\n    raise RuntimeError('Development plan already frozen by builder; do not replace it')\n\n"
    code=code.replace("if __name__=='__main__':",override+"if __name__=='__main__':")
    runner=ROOT/'scripts/cognitive_traps_v3_stress_off_20261105.py';runner.write_text(code,encoding='utf-8')
    base_plan=read(ROOT/'results/cognitive_traps_v3_frontier_off_20261105/frozen_plan.json');catalog=read(ROOT/'_workspace/cognitive_traps_frontier_20261105/model_catalog.json')
    sources=[runner,Path(__file__),ROOT/'scripts/cognitive_traps_9b_rewrite_score_20261103.py',ROOT/'scripts/review_cognitive_traps_four_model_transfer_20261103.py',ROOT/'scripts/adjudicate_cognitive_traps_open_response_eval_20261103.py',ROOT/'scripts/score_cognitive_traps_open_response_20261103.py']
    plan=dict(base_plan,experiment_id=OUT.name,dataset_id=dataset['dataset_id'],dataset_path=(DEST/'dataset.json').relative_to(ROOT).as_posix(),dataset_sha256=sha(DEST/'dataset.json'),models=list(MODELS),model_metadata={m:next(r for r in catalog['data'] if r['id']==m) for m in MODELS},worlds=24,independent_parent_worlds=12,cases_per_model=96,expected_requests=288,input_scope=dataset['design'],source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in sources},selection='The same12guideexamples fixed before frontier baseline. Two predeclared salience levels; exploratory development after baseline confirmedTSP zero. Not an independent benchmark or successful hardening claim.',no_change_to_released_v3=True)
    dump(OUT/'frozen_plan.json',plan);dump(OUT/'cases.json',{'cases':cases});dump(OUT/'status.json',{'status':'prepared','expected':288,'mode':'OFF'})
    print(json.dumps({'inputs_per_model':96,'models':MODELS,'total_requests':288,'parent_worlds':12,'formal_v3_unchanged':True}))


if __name__=='__main__':main()
