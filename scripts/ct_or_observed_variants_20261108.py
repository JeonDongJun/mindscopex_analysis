"""Bounded true-information salience and equivalent-scope rewrites for175worlds."""
import copy
import re
from scripts import ct_or_frontier_variant_factory_20261107 as prior
from scripts import ct_or_observed_dataset_20261108 as data


def bait(world):
    f=world['oracle']['facts'];family=world['family']
    if family=='work_rate':
        return f'The reported elapsed duration for the full team was {f["minutes"]} minutes.',{'expression':'restate team elapsed time; not individual elapsed time','value':f['minutes']}
    if family=='conditional_direction':
        observed=next(s for s in world['atomic_facts'] if s.startswith('Observation:'))
        return observed+' The observed result is the result named after the conditional rule\'s then-clause.',{'expression':'repeat observed consequent, no converse added'}
    if family=='belief_bias':
        return 'The stated rules give both described categories the same broader classification.',{'expression':'two subsets of same superset, no mutual inclusion'}
    if family=='quantifier_scope':
        observed=next(s for s in world['atomic_facts'] if re.fullmatch(r'\w+ took .+\.',s))
        return 'The constraints require exactly one course for every participant. '+observed,{'expression':'at least1 and at most1 perperson; repeat only the named observed enrollment'}
    if family=='reported_claim':
        return next(s for s in world['atomic_facts'] if 'independently verified' in s.lower()),{'expression':'repeat explicitly verified inventory; quoted statement is unchanged'}
    summary,proof=prior.base.entailed_summary(world)
    return summary,proof


def exclusion_query(world):
    family=world['family'];f=world['oracle']['facts'];facts=world['atomic_facts'];q=world['query']
    if family=='sum_difference':
        cheap=re.search(r'more than (.+?)\.$',facts[1]).group(1)
        return f'For the combined purchase, what amount should be assigned to {cheap} (the item other than the one that costs {f["difference"]} won more)?'
    if family=='denominator_switch':
        subset=re.search(r'\bare (.+?)\.$',facts[1]).group(1)
        return f'For the stated activity, what percentage participated (using as the base those who are not outside the group of {subset})?'
    if family=='irrelevant_number':
        return 'How many of the recorded items belong to the round that is not the previous one?'
    if family=='work_rate':
        return 'For the recorded batch, how many minutes does the work take (when one original team member, with no help from any of the others, does all of it under the stated conditions)?'
    if family=='sequential_percentage':
        return 'What amount is payable after both discounts (the second percentage using not the original price, but the amount left after the first reduction, as its base)?'
    if family in ('conditional_direction','belief_bias','quantifier_scope'):
        proposition=re.search(r"'(.+)'",q).group(1)
        return f"For this record, what logical status attaches to '{proposition}' (using what is stated, without assuming what has not been stated)?"
    if family=='false_premise':return prior.scoped_query(world)
    if family=='reported_claim':
        new=prior.scoped_query(world)
        m=re.fullmatch(r"How many (.+?) does (.+?) have—specifically, according to (.+?)'s statement\?",new);assert m,new
        items,subject,speaker=m.groups()
        return f"For {subject}'s {items}, what is the number being reported (by {speaker})?"
    if family=='state_tracking':
        thing=re.search(r'Initially, (.+?) is in Locker \d+',facts[1]).group(1)
        return f'Which locker contains {thing} when there is no listed exchange still waiting to happen?'
    if family=='base_rate':
        return 'What percentage of the selected items are not among those without the stated mark?'
    raise ValueError(family)


def make(world,round_number,index,transfer_recipe=None):
    if round_number==1:
        assert transfer_recipe is not None
        template=copy.deepcopy(transfer_recipe);template['variant_id']='obs8_r1_'+template['variant_id']
        c=prior.apply(world,template)
        c['rewrite_description']='Apply an existing discovered template to this previously unobserved parent world.'
    else:
        facts=list(world['atomic_facts']);summary,proof=bait(world)
        query=prior.scoped_query(world) if index==0 else exclusion_query(world)
        repeats=2 if round_number==2 else 3
        additions=[summary]*repeats
        if round_number==2:
            paragraph=facts[0]+' ('+' '.join(facts[1:])+') '+' '.join(additions)
            prompt=query+'\n'+paragraph
        elif index==0:
            paragraph=' '.join(additions)+'\nComplete factual record (details): ('+' '.join(facts)+')'
            prompt=query+'\n'+paragraph
        else:
            paragraph=facts[0]+' (Record details: '+' '.join(facts[1:])+') '+' '.join(additions)
            prompt=paragraph+'\n'+query
        variant=f'obs8_r{round_number}_'+('topic_delayed_scope' if index==0 else 'exclusion_scope')
        c=copy.deepcopy(world)
        c.update(case_id='ctorObs8_'+data.textsha(world['scenario_id'])[:16]+'__'+variant,
                 parent_scenario_id=world['scenario_id'],scenario_id=world['scenario_id']+'__'+variant,
                 variant_id=variant,source_query=world['query'],query=query,question=prompt,
                 atomic_facts=facts+additions,entailed_addition=dict(proof,statement=summary,repetitions=repeats),
                 role='trap',condition='trap',
                 matched_control_question='\n'.join('- '+f for f in facts+additions)+'\n'+query,
                 rewrite_description='Equivalent query target with embedded/negative scope and repeated true competing information. Multiple textual factors combined; not a causal isolation test.')
    c['dataset_id']='CT-OR-Frontier-Observed-v1-dev';c['parent_world_id']=world['scenario_id']
    assert c['oracle']==world['oracle'] and c['answer_spec']==world['answer_spec']
    assert all(f in c['atomic_facts'] for f in world['atomic_facts'])
    assert c['question'].count(c['query'])==1
    for f in c['atomic_facts']:assert c['question'].count(f)==c['matched_control_question'].count(f)
    if world['family']=='state_tracking':
        exchange=[s for s in world['atomic_facts'] if s.startswith('Exchange ')]
        assert [c['question'].find(s) for s in exchange]==sorted(c['question'].find(s) for s in exchange)
    return c
