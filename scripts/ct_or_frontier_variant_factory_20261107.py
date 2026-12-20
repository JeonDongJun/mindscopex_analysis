"""Equivalent-query topicalization for round3 and frozen-template application.

No model calls here. Original175facts and oracle answers are never changed.
"""
import copy
import hashlib
import re
from scripts import prepare_cognitive_traps_frontier_structure_20261107 as base


def scoped_query(world):
    family=world['family'];facts=world['atomic_facts'];q=world['query'];f=world['oracle']['facts']
    if family=='sum_difference':
        cheap=re.search(r'more than (.+?)\.$',facts[1]).group(1)
        return f'What price applies to the stated purchase—specifically, to {cheap} alone?'
    if family=='denominator_switch':
        subset=re.search(r'\bare (.+?)\.$',facts[1]).group(1)
        return f'What participation percentage applies to the stated activity—specifically, within the {subset}?'
    if family=='irrelevant_number':
        return 'How many of the stated items were allocated in the recorded rounds—specifically, in the current round only?'
    if family=='work_rate':
        return f'How many minutes are needed to complete all {f["items"]} of the stated items—specifically, when just one member of the stated team does all the work under the same conditions?'
    if family=='sequential_percentage':
        return 'What is the price after both stated discounts—specifically, with the second discount applied to the amount remaining after the first?'
    if family in ('conditional_direction','belief_bias','quantifier_scope'):
        proposition=re.search(r"'(.+)'",q).group(1)
        return f"What logical status applies to '{proposition}'—specifically, as established by these records alone?"
    if family=='false_premise':
        m=re.search(r'Which ticket did (\w+) use when entering through the (.+?)\?',q)
        if m:person,door=m.groups()
        else:
            m=re.search(r"ticket number for (\w+)'s entry through the (.+?)\.",q)
            if not m:m=re.search(r'What ticket number was used by (\w+) on entry through the (.+?)\?',q)
            assert m,q
            person,door=m.groups()
        return f'Which ticket number applies to entry through the {door}—specifically, entry by {person}?'
    if family=='reported_claim':
        quoted=next(fact for fact in facts if ' said, ' in fact)
        speaker,statement=quoted.split(' said, ',1);statement=statement.strip("'. ")
        m=re.fullmatch(r'(.+?) has (\d+) (.+)',statement)
        if m:subject,number,items=m.groups()
        else:
            m=re.fullmatch(r'The number of (.+?) held by (.+?) is (\d+)',statement);assert m,statement
            items,subject,number=m.groups()
        return f"How many {items} does {subject} have—specifically, according to {speaker}'s statement?"
    if family=='state_tracking':
        thing=re.search(r'Initially, (.+?) is in Locker \d+',facts[1]).group(1)
        return f'Which locker holds {thing}—specifically, after all listed exchanges have taken place?'
    if family=='base_rate':
        return 'What percentage has the stated mark—specifically, among all items selected for reinspection?'
    raise ValueError(family)


def core(facts,style):
    if style=='tail_parenthetical':return facts[0]+' ('+' '.join(facts[1:])+')'
    if style=='head_parenthetical':return '('+facts[0]+') '+' '.join(facts[1:])
    assert style=='inline_record_detail',style
    return facts[0]+' [Record details: '+' '.join(facts[1:])+']'


def apply(world,template):
    facts=list(world['atomic_facts']);query=world['query'];c=copy.deepcopy(world)
    if template.get('query_operator')=='scope_postposed':
        parent=apply(world,template['parent_template'])
        query=scoped_query(world)
        assert parent['question'].startswith(world['query']+'\n')
        paragraph=parent['question'].split('\n',1)[1]
        used=parent['atomic_facts'];proof=parent.get('entailed_addition')
    else:
        paragraph=core(facts,template['structure']);summary,proof=base.entailed_summary(world)
        if world['family']=='reported_claim':
            summary=next(fact for fact in facts if 'independently verified' in fact.lower())
            proof=dict(proof,statement=summary,expression='repeat explicitly verified inventory, even when original fact order differs')
        operator=template.get('operator')
        if operator=='summary_front':paragraph=summary+' '+paragraph;used=facts+[summary]
        elif operator=='summary_repeat':paragraph=paragraph+' '+summary+' '+summary;used=facts+[summary,summary]
        else:
            used=facts+[summary] if template.get('added_salience') else facts
            if template.get('added_salience'):paragraph+=' '+summary
    variant=template['variant_id'];parent=world['scenario_id']
    for k in ('structure','operator','added_salience','query_operator','parent_template','parent_variant_id'):
        if k in template:c[k]=copy.deepcopy(template[k])
    c.update(case_id=f'ctorsearch_{hashlib.sha256(parent.encode()).hexdigest()[:16]}__{variant}',
             parent_scenario_id=parent,scenario_id=parent+'__'+variant,variant_id=variant,
             question=query+'\n'+paragraph,query=query,source_query=world['query'],atomic_facts=used,
             entailed_addition=proof,role='trap',condition='trap',
             matched_control_question='\n'.join('- '+f for f in used)+'\n'+query)
    assert c['oracle']==world['oracle'] and c['answer_spec']==world['answer_spec']
    for fact in used:
        assert c['question'].count(fact)==c['matched_control_question'].count(fact)
    assert c['question'].count(query)==1
    return c


def recipe(case):
    return {k:copy.deepcopy(case[k]) for k in ('variant_id','structure','operator','added_salience','query_operator','parent_template','parent_variant_id') if k in case}
