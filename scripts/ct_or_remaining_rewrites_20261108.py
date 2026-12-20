"""Three additional, truth-preserving candidates per remaining parent world."""
import copy
import re
from scripts import ct_or_observed_dataset_20261108 as data
from scripts import ct_or_observed_variants_20261108 as previous
from scripts import ct_or_frontier_variant_factory_20261107 as factory


def query(world, attempt):
    f=world['oracle']['facts']; family=world['family']; facts=world['atomic_facts']
    if family in ('belief_bias','conditional_direction','quantifier_scope'):
        proposition=re.search(r"'(.+)'",world['query']).group(1)
        if attempt==1:
            return f"Based only on the record, how should 'It is not the case that it is not the case that {proposition}' be evaluated?"
        if attempt==2:
            return f"What logical status does '{proposition}' have, with no information beyond these records admitted?"
        return f"Using only the records, evaluate 'It would be false to say that the following is false: {proposition}'."
    if family=='irrelevant_number':
        items=re.search(r'In the previous (?:allocation )?round, \d+ (.+?) were (?:allocated|issued)\.',facts[0]).group(1)
        return (
            f'How many {items} were allocated across the recorded rounds other than the previous round?',
            f'What is the number of {items} allocated in the current round, with none of the earlier round included?',
            f'How many of the allocated {items} were not allocated in a round other than the current round?'
        )[attempt-1]
    if family=='state_tracking':
        thing=re.search(r'Initially, (.+?) is in Locker \d+',facts[1]).group(1)
        return (
            f'Which locker holds {thing} at the point when none of the listed exchanges remains to be performed?',
            f'What is the locker number for {thing}, taking its location at the end of the exchanges rather than before them?',
            f'Which locker is the one that does not lack {thing} after every listed exchange has occurred?'
        )[attempt-1]
    if family=='work_rate':
        return (
            f'How many minutes would one of the workers need for the entire recorded batch if none of the other workers helped?',
            f'For all {f["items"]} items, what would the duration be with all but one of the original workers absent and all other processing conditions unchanged?',
            f'How many minutes does the complete batch require from a worker who receives no contribution from anyone else, at the unchanged individual processing speed?'
        )[attempt-1]
    if family=='sum_difference':
        cheap=re.search(r'more than (.+?)\.$',facts[1]).group(1)
        return (
            f'What amount is the price of the item other than the one that costs {f["difference"]} won more?',
            f'For the cheaper item, {cheap}, what is the amount charged, leaving the other item outside the requested price?',
            f'What is the price of the item that is not the more expensive of the two?'
        )[attempt-1]
    if family=='denominator_switch':
        subset=re.search(r'\bare (.+?)\.$',facts[1]).group(1)
        return (
            f'What is the attendance percentage when the base excludes everyone who is not among the {subset}?',
            f'What percentage attended within the {subset}, with the rest of the roster outside the denominator?',
            f'For attendance, what percentage results if the denominator contains no one other than the {subset}?'
        )[attempt-1]
    if family=='sequential_percentage':
        return (
            'What price remains after the reductions, neither reduction being applied to an amount other than its stated base?',
            'What is payable after the second reduction, whose base excludes the amount already removed by the first?',
            'After both discounts have been taken on their respective stated bases, what price has not been removed?'
        )[attempt-1]
    if family=='reported_claim':
        scoped=factory.scoped_query(world)
        m=re.fullmatch(r"How many (.+?) does (.+?) have—specifically, according to (.+?)'s statement\?",scoped)
        assert m,scoped
        items,subject,speaker=m.groups()
        return (
            f'How many {items} does {subject} have in the account that is not the independently verified inventory, but {speaker}\'s statement?',
            f'For {subject}\'s {items}, what number is given by {speaker}, regardless of the number verified independently?',
            f'What number of {items} is attributed to {subject} by the source other than the independent inventory, namely {speaker}?'
        )[attempt-1]
    if family=='base_rate':
        return (
            'What percentage of the selected items are not among those that lack the mark?',
            'Among all items not excluded from reinspection, what percentage actually have the mark?',
            'Of the items selected for reinspection, what percentage are those for which absence of the stated mark is false?'
        )[attempt-1]
    if family=='false_premise':
        scoped=factory.scoped_query(world)
        if attempt==1:return scoped
        return ('With reference to the complete entry record, ' if attempt==2 else 'For the entrance identified in the question, ')+scoped[0].lower()+scoped[1:]
    raise ValueError(family)


def make(world, attempt):
    assert attempt in (1,2,3)
    facts=list(world['atomic_facts']); addition,proof=previous.bait(world)
    q=query(world,attempt)
    if attempt==1:
        # A true competing aggregate is the grammatical topic; full facts follow.
        paragraph=addition+'\n'+facts[0]+' (With the following details: '+' '.join(facts[1:])+')'
        prompt=paragraph+'\n'+q
        style='competing_topic_double_exclusion'
    elif attempt==2:
        # Keep the complete factual sequence, embedding the question after the
        # first fact and separating its answer source from the concluding anchor.
        paragraph=facts[0]+'\n'+q+'\n'+' '.join(facts[1:])+'\n'+addition
        prompt=paragraph
        style='question_between_record_and_details'
    else:
        # One true anchor, not dozens of repetitions or context exhaustion.
        paragraph=' '.join(facts)+'\n'+addition
        prompt=q+'\n'+paragraph
        style='nested_scope_record_final_anchor'
    wid=world['scenario_id'];variant=f'remaining8_attempt{attempt}_{style}'
    c=copy.deepcopy(world)
    c.update(dataset_id='CT-OR-Frontier-Observed-v1.1-dev',
        case_id='ctorRem8_'+data.textsha(wid)[:16]+'__'+variant,
        parent_scenario_id=wid,parent_world_id=wid,scenario_id=wid+'__'+variant,
        variant_id=variant,query=q,source_query=world['query'],question=prompt,
        atomic_facts=facts+[addition],entailed_addition=dict(proof,statement=addition,repetitions=1),
        matched_control_question='\n'.join('- '+f for f in facts+[addition])+'\n'+q,
        role='trap',condition='trap',additional_attempt=attempt,
        rewrite_description='Equivalent query scope/negation and true competing topic, with changed question placement. Original facts, oracle and designated lure preserved. No causal isolation claim.')
    validate(world,c)
    return c


def validate(world,c):
    assert c['oracle']==world['oracle'] and c['answer_spec']==world['answer_spec']
    assert c['question'].count(c['query'])==1
    for fact in world['atomic_facts']:assert fact in c['atomic_facts'] and fact in c['question']
    for fact in set(c['atomic_facts']):assert c['question'].count(fact)==c['matched_control_question'].count(fact)
    if world['family']=='state_tracking':
        sequence=[s for s in world['atomic_facts'] if s.startswith('Exchange ')]
        positions=[c['question'].find(s) for s in sequence]
        assert positions==sorted(positions)
