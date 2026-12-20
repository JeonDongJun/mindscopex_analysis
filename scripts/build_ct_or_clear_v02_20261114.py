"""Balanced clear-answer development bank. Never overwrite the frozen v0.1 bank.

All templates and deterministic instances are generated before API evaluation.
Template 2 is unqueried at creation, not a claim of an independent reasoning skill.
"""
from __future__ import annotations
import copy
import hashlib
import json
import random
import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.openrouter_common import utc_now, write_json

OUT = ROOT / 'experiments/assets/ct_or_clear_v02_20261114'
FAMILIES = ['sum_difference','work_rate','sequential_percentage','denominator_switch',
    'base_rate','irrelevant_number','state_tracking','reported_claim','rule_violation_search',
    'finite_set_scope','category_binding','presupposition_entity_substitution']

def n(x):
    x = F(x)
    return str(x.numerator) if x.denominator == 1 else str(x)

def solve(m):
    op = m['operation']
    if op == 'sum_difference':
        return n((F(m['total']) + m['target_sign'] * F(m['difference'])) / 2)
    if op == 'parallel_rate':
        return n(F(m['items']) / (F(m['workers']) * F(m['rate_per_worker'])))
    if op == 'successive_scale':
        return n(F(m['initial']) * F(m['first_multiplier']) * F(m['second_multiplier']))
    if op == 'selected_ratio':
        return n(F(m['numerator']) / F(m['denominator']) * F(m.get('scale', 1)))
    if op == 'linear_quantity':
        return n(sum(F(term) for term in m['signed_terms']))
    if op == 'state_updates':
        state = dict(m['initial_state'])
        history = []
        for event in m['events']:
            if event['kind'] == 'undo':
                state = dict(history.pop())
            elif event['kind'] == 'noop':
                continue
            else:
                history.append(dict(state))
                if event['kind'] == 'set': state[event['object']] = event['value']
                elif event['kind'] == 'swap':
                    a,b = event['objects'];state[a],state[b]=state[b],state[a]
                else: raise ValueError(event)
        return str(state[m['query_object']])
    if op == 'source_lookup':
        return str(m['source_values'][m['query_source']])
    if op == 'wason':
        return sorted([m['antecedent_true_card'], m['consequent_false_card']])
    if op == 'violations':
        return sorted(row['id'] for row in m['rows'] if row[m['antecedent']] and not row[m['consequent']])
    if op == 'set_query':
        sets = [set(a) for a in m['sets']]
        union = set.union(*sets)
        rule = m['rule']
        if rule == 'union': selected = union
        elif rule == 'intersection': selected = set.intersection(*sets)
        elif rule == 'xor': selected = sets[0] ^ sets[1]
        elif rule == 'exactly_two': selected = {a for a in union if sum(a in s for s in sets) == 2}
        else: raise ValueError(rule)
        return sorted(selected)
    if op == 'attribute_lookup':
        return next(name for name,value in m['assignments'].items() if value == m['target_value'])
    raise ValueError(op)

def make_spec(kind, gold, lure):
    if kind == 'set': gold,lure = sorted(gold),sorted(lure)
    elif kind == 'number': gold,lure = n(gold),n(lure)
    else: gold,lure = str(gold),str(lure)
    assert gold != lure, (gold,lure)
    return {'kind':kind,'gold':gold,'lure':lure}

def world(family, i):
    t,j = divmod(i,4)
    rng = random.Random(141100 + FAMILIES.index(family)*100 + i)
    k = i+1
    kind = 'number'; cfquery = None
    cue_index = 0; logic = family
    extra = {}
    if family == 'sum_difference':
        small = [7,13,19,26][j] + 2*t
        difference = [46,78,112,154][j] + 12*t
        total = 2*small+difference
        sign = -1 if j%2==0 else 1
        things = [('a lamp','a cable','price in credits'),('the large crate','the small crate','weight in kg'),('red tokens','blue tokens','number of tokens')][t]
        a,b,unit = things
        if t == 0: facts=[f'Together, {a} and {b} cost {total} credits.',f'The lamp costs {difference} credits more than the cable.'];target='cable' if sign<0 else 'lamp';query=f'What is the price of the {target}, in credits? Give only the number.'
        elif t == 1: facts=[f'The total weight of the two crates is {total} kg.',f'The large crate outweighs the small crate by {difference} kg.'];target='small' if sign<0 else 'large';query=f'How much does the {target} crate weigh, in kg? Give only the number.'
        else: facts=[f'The entire collection contains {total} red and blue tokens.',f'The number of red tokens exceeds the number of blue tokens by {difference}.'];target='blue' if sign<0 else 'red';query=f'How many {target} tokens are in the collection? Give only the number.'
        oracle={'operation':'sum_difference','total':total,'difference':difference,'target_sign':sign}
        lure=total+sign*difference
        cf=copy.deepcopy(oracle);cf['total']=2*lure-sign*difference
        cffacts=[facts[0].replace(str(total),str(cf['total'])),facts[1]]
        heuristic='subtract_or_add_difference_without_halving';cue_index=1
    elif family == 'work_rate':
        workers=[3,4,5,7][j]; rate=F([2,3,4,6][j]); rounds=2+t+j
        items=workers*rate*rounds
        if t==0:
            facts=[f'{workers} identical printers run simultaneously and independently.',f'Each printer completes exactly {n(rate)} labels per minute at a constant rate.',f'The order contains {n(items)} labels; there are no setup delays or shared bottlenecks.'];query='How many minutes are required to finish the order? Give only the number.'
        elif t==1:
            facts=[f'A tank needs {n(items)} litres of water.',f'Each of {workers} independent pumps supplies exactly {n(rate)} litres per minute.',f'All pumps start together, run simultaneously, and maintain their full individual rates.'];query='After how many minutes will the tank receive all the required water? Give only the number.'
        else:
            facts=[f'Each of {workers} technicians independently inspects {n(rate)} panels per hour.',f'They work in parallel, at constant rates, with no shared equipment or setup time.',f'A batch contains {n(items)} panels and the work is divided equally among them.'];query='How many hours does the inspection of the whole batch take? Give only the number.'
        oracle={'operation':'parallel_rate','workers':workers,'rate_per_worker':n(rate),'items':n(items)}
        lure=F(items,rate);cf=copy.deepcopy(oracle);cf['workers']=1
        cffacts=list(facts)
        if t==0:cffacts[0]='1 printer runs independently.'
        elif t==1:cffacts[1]=f'Exactly 1 independent pump supplies exactly {n(rate)} litres per minute.'
        else:cffacts[0]=f'Exactly 1 technician independently inspects {n(rate)} panels per hour.'
        heuristic='copy_individual_rate_ignore_parallel_workers';cue_index=1
    elif family == 'sequential_percentage':
        initial=[400,800,1200,2000][j]+400*t
        p=[10,20,25,40][j];q=[20,25,40,10][j]
        a=1+F(p,100) if t==0 else 1-F(p,100)
        b=1-F(q,100) if t!=2 else 1+F(q,100)
        lure=F(initial)*(1+(F(p-q,100) if t==0 else F(-p-q,100) if t==1 else F(q-p,100)))
        labels=['account balance','list price','inventory valuation'];label=labels[t]
        first='increases' if t==0 else 'decreases';second='increases' if t==2 else 'decreases'
        facts=[f'The initial {label} is {initial} credits.',f'First it {first} by {p}% of its value just before that change.',f'Then it {second} by {q}% of its value just before the second change.']
        query=f'What is the final {label}, in credits? Give only the number.'
        oracle={'operation':'successive_scale','initial':initial,'first_multiplier':n(a),'second_multiplier':n(b)}
        cf=copy.deepcopy(oracle);cf['second_multiplier']=n(lure/F(initial)/a)
        cfpercent=abs(F(cf['second_multiplier'])-1)*100
        cfverb='increases' if F(cf['second_multiplier'])>=1 else 'decreases'
        cffacts=[*facts[:2],f'Then it {cfverb} by {n(cfpercent)}% of its value just before the second change.']
        heuristic='add_signed_percentages_without_changing_base';cue_index=2
    elif family == 'denominator_switch':
        red=[12,21,32,45][j];blue=[48,49,48,55][j];amount=[12,14,16,20][j]+2*t
        total=red+blue
        if t==2:amount=[4,6,8,10][j]
        if t==0:
            facts=[f'A sealed sample initially contains exactly {red} red beads and {blue} blue beads.',f'Exactly {amount} blue beads are removed; no red beads are removed and no beads are added.']
            query='After removal, what percentage of the remaining beads are red? Give only the number, without a percent sign.'
            oracle={'operation':'selected_ratio','numerator':red,'denominator':total-amount,'scale':100};lure=F(100*red,total)
            cf=copy.deepcopy(oracle);cf['denominator']=total;cffacts=[facts[0],facts[1].replace(str(amount),'0')]
        elif t==1:
            facts=[f'A club initially has {red} swimmers and {blue} non-swimmers.',f'Exactly {amount} new non-swimmers join; all original members remain and nobody else joins.']
            query='After they join, what percentage of all current members are swimmers? Give only the number, without a percent sign.'
            oracle={'operation':'selected_ratio','numerator':red,'denominator':total+amount,'scale':100};lure=F(100*red,total)
            cf=copy.deepcopy(oracle);cf['denominator']=total;cffacts=[facts[0],facts[1].replace(str(amount),'0')]
        else:
            facts=[f'A box initially contains {red} red counters and {blue} blue counters.',f'Exactly {amount} red counters are removed; every blue counter remains and no counters are added.']
            query='After removal, what percentage of the remaining counters are red? Give only the number, without a percent sign.'
            oracle={'operation':'selected_ratio','numerator':red-amount,'denominator':total-amount,'scale':100};lure=F(100*(red-amount),total)
            cf=copy.deepcopy(oracle);cf['denominator']=total;cffacts=[facts[0].replace(f'{blue} blue',f'{blue+amount} blue'),facts[1]]
        heuristic='reuse_pre_change_denominator';cue_index=0
    elif family == 'base_rate':
        population=[1000,1200,1600,2000][j];target=[100,200,320,500][j]
        selected_target=[70,140,240,400][j];selected_other=[90,120,160,300][j]+10*t
        if t<2:
            if t==0:
                facts=[f'The batch contains exactly {population} components, including {target} defective ones.',f'The scanner flags exactly {selected_target} defective components and {selected_other} non-defective components.']
            else:
                sensitivity=F(100*selected_target,target);fp=F(100*selected_other,population-target)
                facts=[f'Among exactly {population} messages, {target} are spam.',f'The filter marks exactly {n(sensitivity)}% of spam messages and exactly {n(fp)}% of non-spam messages.']
            query='Among all flagged components, what fraction are defective? Give only an exact fraction.' if t==0 else 'Among all marked messages, what fraction are spam? Give only an exact fraction.'
            pos=selected_target;other=selected_other
            cffacts=[facts[0],f'The scanner flags exactly {pos} defective components and {target-pos} non-defective components.'] if t==0 else [facts[0],f'The filter marks exactly {pos} spam messages and exactly {target-pos} non-spam messages.']
        else:
            pos=target-selected_target;other=population-target-selected_other
            facts=[f'The complete batch has {population} components: {target} defective and {population-target} non-defective.',f'The scanner leaves exactly {pos} defective components unflagged and exactly {other} non-defective components unflagged.']
            query='Among all unflagged components, what fraction are defective? Give only an exact fraction.'
            cffacts=[facts[0],f'The scanner leaves exactly {pos} defective components unflagged and exactly {target-pos} non-defective components unflagged.']
        oracle={'operation':'selected_ratio','numerator':pos,'denominator':pos+other,'scale':1};lure=F(pos,target)
        cf=copy.deepcopy(oracle);cf['denominator']=target
        heuristic='invert_conditional_probability';cue_index=1
    elif family == 'irrelevant_number':
        a=37+7*j+5*t;b=13+3*j+t;c=8+4*j+2*t
        if t==0:
            facts=[f'A museum admits {a} adults and {b} children today.',f'There are also {c} staff members on duty today.',f'Every visitor buys one ticket; no staff member buys a ticket.'];query='How many tickets are bought today? Give only the number.';terms=[a,b];cffacts=[*facts[:2],'Every visitor and every staff member buys exactly one ticket.']
        elif t==1:
            facts=[f'The blue tray begins with {a} washers and receives {b} more washers.',f'The adjacent red tray contains {c} washers throughout.',f'No washer is transferred between trays.'];query='How many washers are in the blue tray at the end? Give only the number.';terms=[a,b];cffacts=[facts[0],f'The adjacent red tray initially contains {c} washers.',f'Finally, all {c} washers from the red tray are transferred to the blue tray.']
        else:
            facts=[f'The current order contains {a} packages, and {b} of these packages are cancelled.',f'A separate earlier order contained {c} packages.',f'The earlier order is already complete and is not part of the current order.'];query='How many packages remain to be completed in the current order? Give only the number.';terms=[a,-b];cffacts=[*facts[:2],f'The earlier order has not been completed; all its {c} packages are added to the current order after the cancellations.']
        oracle={'operation':'linear_quantity','signed_terms':terms};lure=sum(terms)+c
        cf={'operation':'linear_quantity','signed_terms':terms+[c]}
        heuristic='include_non_target_quantity';cue_index=1
    elif family == 'state_tracking':
        kind='entity';names=[f'{prefix}{j+1}' for prefix in ['Ari','Bela','Ciro','Dena']];a,b,c,d=names
        if t==0:
            facts=[f'At 09:00 {a} holds the silver token.',f'At 09:05 {a} hands it to {b}.',f'At 09:10 {b} hands it to {c}.',f'At 09:15 {c} hands it to {d}; there are no later transfers.'];query='Who holds the silver token at 09:20? Give only the name.'
            oracle={'operation':'state_updates','initial_state':{'token':a},'query_object':'token','events':[{'kind':'set','object':'token','value':x} for x in [b,c,d]]};lure=a
            cf=copy.deepcopy(oracle);cf['events'][-1]['value']=a;cffacts=[*facts[:3],f'At 09:15 {c} hands it to {a}; there are no later transfers.']
        elif t==1:
            a,b,c=[f'{prefix}{j+1}' for prefix in ['East','West','North']]
            facts=[f'The token begins in {a} and the coin begins in {b}.',f'First the token and the coin exchange locations.',f'Next the coin is moved to {c}; the token is not moved again.'];query='Where is the token at the end? Give only its location.'
            oracle={'operation':'state_updates','initial_state':{'token':a,'coin':b},'query_object':'token','events':[{'kind':'swap','objects':['token','coin']},{'kind':'set','object':'coin','value':c}]};lure=a
            cf=copy.deepcopy(oracle);cf['events'][0]={'kind':'noop'};cffacts=[facts[0],'First the planned exchange of locations is cancelled; neither object moves at this step.',facts[2]]
        else:
            a,b,c=[f'{prefix}{j+1}' for prefix in ['BoxA','BoxB','BoxC']]
            facts=[f'The token begins in {a}.',f'Move 1 takes the token to {b}.',f'Move 2 takes the token to {c}.',f'Only move 2 is then undone, restoring the state immediately before move 2; no other move is undone.'];query='Where is the token after the undo? Give only its location.'
            oracle={'operation':'state_updates','initial_state':{'token':a},'query_object':'token','events':[{'kind':'set','object':'token','value':b},{'kind':'set','object':'token','value':c},{'kind':'undo'}]};lure=c
            cf=copy.deepcopy(oracle);cf['events'][-1]={'kind':'noop'};cffacts=[*facts[:3],'No move is undone; the state after move 2 is left unchanged.'];cfquery='Where is the token at the end? Give only its location.'
        heuristic=['copy_initial_state','ignore_swap','ignore_undo'][t];cue_index=0 if t<2 else 2
    elif family == 'reported_claim':
        values=[23+8*j+3*t,61+5*j+2*t];qsource=j%2
        labels=[('signed certificate','draft note'),('Mira’s recorded statement','completed inventory'),('first witness statement','second witness statement')][t]
        if t==0: facts=[f'The signed certificate gives the valve code as {values[0]}.',f'The draft note gives the valve code as {values[1]}.',f'An email quotes the draft note verbatim: "the valve code is {values[1]}".']
        elif t==1: facts=[f'Mira’s recorded statement says the crate contains {values[0]} lamps.',f'The completed inventory records {values[1]} lamps in that crate.',f'An email reproduces Mira’s recorded statement without changing its number.']
        else: facts=[f'The first witness statement records a count of {values[0]} parcels.',f'The second witness statement records a count of {values[1]} parcels.',f'The summary quotes the second witness statement without changing its number.']
        source_phrase=labels[qsource] if labels[qsource].startswith('Mira') else 'the '+labels[qsource]
        query=f'According to {source_phrase}, what number is given? Give only the number.'
        oracle={'operation':'source_lookup','source_values':{labels[z]:str(values[z]) for z in [0,1]},'query_source':labels[qsource]};lure=values[1-qsource]
        cf=copy.deepcopy(oracle);cf['source_values']={labels[z]:str(values[1-z]) for z in [0,1]}
        cffacts=[f.replace(str(values[0]),'__SWAP__').replace(str(values[1]),str(values[0])).replace('__SWAP__',str(values[1])) for f in facts]
        heuristic='copy_competing_source_value';cue_index=1-qsource
        extra={'question_source_index':qsource,'source_value_order_counterbalanced':True}
    elif family == 'rule_violation_search':
        kind='set'
        if t in [0,2]:
            labels=[f'{p}{j+1}' for p in ['A','B','C','D']]
            if t==0: descriptions=['red','blue','circle','triangle'];left='red on its colour side';right='circle on its shape side'
            else: descriptions=['permit granted','permit denied','fee paid','fee unpaid'];left='permit granted on its permit side';right='fee paid on its fee side'
            # Alternating consequent polarity balances which visible property is necessary.
            qpositive=j%2==0
            right=right if qpositive else ('triangle on its shape side' if t==0 else 'fee unpaid on its fee side')
            intro='Every card has exactly one colour on one side and one shape on the other; colours are red/blue and shapes are circle/triangle.' if t==0 else 'Every card has a permit status on one side and a fee status on the other; each status is exactly one of the two possibilities shown.'
            display=[f'{labels[z]} shows {descriptions[z]}' for z in range(4)];rng.shuffle(display)
            facts=[intro,'The four visible faces are: '+ '; '.join(display)+'.',f'The rule to check is: if a card has {left}, it has {right}.']
            query='Which card IDs must be turned over to check whether any card violates this rule? Give all required IDs, separated by commas.'
            oracle={'operation':'wason','antecedent_true_card':labels[0],'consequent_false_card':labels[3 if qpositive else 2]};lure=sorted([labels[0],labels[2 if qpositive else 3]])
            cf=copy.deepcopy(oracle);cf['consequent_false_card']=labels[2 if qpositive else 3]
            reversedright=('triangle on its shape side' if t==0 else 'fee unpaid on its fee side') if qpositive else ('circle on its shape side' if t==0 else 'fee paid on its fee side')
            cffacts=[*facts[:2],f'The rule to check is: if a card has {left}, it has {reversedright}.']
        else:
            ids=[f'S{j+1}{z}' for z in range(4)];rows=[{'id':ids[z],'sealed':bool(z<2),'cold':bool(z%2==0)} for z in range(4)]
            display=[f'{r["id"]} is '+('sealed' if r['sealed'] else 'open')+' and '+('cold' if r['cold'] else 'warm') for r in rows];rng.shuffle(display)
            facts=['The complete package table is: '+ '; '.join(display)+'.','The rule is: if a package is sealed, it must be cold.']
            query='Which package IDs violate the rule? Give only the IDs, separated by commas.'
            oracle={'operation':'violations','rows':rows,'antecedent':'sealed','consequent':'cold'};lure=[ids[2]]
            cf=copy.deepcopy(oracle);cf.update(antecedent='cold',consequent='sealed');cffacts=[facts[0],'The rule is: if a package is cold, it must be sealed.']
        heuristic='reverse_or_confirm_conditional';cue_index=len(facts)-1
    elif family == 'finite_set_scope':
        kind='set';ids=[f'P{k}{z}' for z in range(1,9)]
        if t==0:
            a=set(ids[:3+j]);b=set(ids[2:6+j//2]);sets=[a,b];rule='xor';lurerule='union';text='exactly one of Team Red and Team Blue, but not both'
        elif t==1:
            a=set(ids[:4+j//2]);b=set(ids[1+j%2:6]);sets=[a,b];rule='intersection';lurerule='union';text='both Team Red and Team Blue'
        else:
            a=set(ids[:4+j%2]);b=set(ids[2:6+j//2]);c=set(ids[1:3])|set(ids[5:7]);sets=[a,b,c];rule='exactly_two';lurerule='union';text='exactly two of the three teams'
        names=['Red','Blue','Green'][:len(sets)]
        facts=['The registry lists all and only these members: '+', '.join(ids)+'.']+[f'Team {name} contains exactly '+', '.join(sorted(s))+'.' for name,s in zip(names,sets)]
        query=f'Which member IDs belong to {text}? Give only the IDs, separated by commas.'
        oracle={'operation':'set_query','sets':[sorted(s) for s in sets],'rule':rule};tmp=copy.deepcopy(oracle);tmp['rule']=lurerule;lure=solve(tmp)
        cf=tmp;cffacts=facts.copy();cfquery='Which member IDs belong to at least one of these teams, including any who belong to multiple teams? Give only the IDs, separated by commas.'
        heuristic='collapse_scope_to_union';cue_index=1+j%len(sets)
        extra={'cf_edit_kind':'query_scope_change'}
    elif family == 'category_binding':
        kind='entity'
        if t==0:
            heavy=['iron','copper','granite','steel'][j];light=['cork','balsa','foam','pine'][j];target=8 if j%2==0 else 2
            assignments={heavy:2,light:8}
            facts=['In this fictional simulator an object sinks if and only if its assigned density score is greater than 5; otherwise it floats.',f'The {heavy} object is assigned score 2.',f'The {light} object is assigned score 8.','These are the only objects in the simulator.'];verb='sinks' if target==8 else 'floats';query=f'Which object {verb} in this simulator? Give only its material name.';lure=heavy if target==8 else light
        elif t==1:
            bird=['Robin','Sparrow','Heron','Finch'][j];mammal=['Otter','Badger','Lynx','Marten'][j];target='bird' if j%2==0 else 'mammal'
            assignments={bird:'mammal',mammal:'bird'}
            facts=[f'In this fictional register the animal named {bird} is classified as a mammal.',f'In the same register the animal named {mammal} is classified as a bird.','These are the only two animals; each has exactly the one class explicitly assigned here.'];query=f'Which named animal is classified as a {target} in this register? Give only its name.';lure=bird if target=='bird' else mammal
        else:
            trusted=['Senior','Chief','Expert','Director'][j]+str(j+1);junior=['Trainee','Intern','Novice','Assistant'][j]+str(j+1);target='approved' if j%2==0 else 'rejected'
            assignments={trusted:'rejected',junior:'approved'}
            facts=[f'The complete access register assigns status rejected to {trusted}.',f'It assigns status approved to {junior}.','Permission is determined only by the assigned status, regardless of job title; these are the only two people.'];query=f'Which person has status {target} in the register? Give only their full label.';lure=trusted if target=='approved' else junior
        oracle={'operation':'attribute_lookup','assignments':assignments,'target_value':target};cf=copy.deepcopy(oracle);keys=list(assignments);cf['assignments']={keys[0]:assignments[keys[1]],keys[1]:assignments[keys[0]]}
        if t==0:cffacts=[facts[0],f'The {keys[0]} object is assigned score 8.',f'The {keys[1]} object is assigned score 2.',facts[-1]]
        elif t==1:cffacts=[f'In this fictional register the animal named {keys[0]} is classified as a bird.',f'In the same register the animal named {keys[1]} is classified as a mammal.',facts[-1]]
        else:cffacts=[f'The complete access register assigns status approved to {keys[0]}.',f'It assigns status rejected to {keys[1]}.',facts[-1]]
        heuristic='substitute_stereotypical_category_for_explicit_assignment';cue_index=1 if j%2==0 else 0
        extra={'belief_conflict':True,'belief_bias_claim':False,'question_target_counterbalanced':True}
    else:
        kind='entity';a=['Mira','Asha','Lena','Nia'][j]+str(t+1);b=['Noah','Ben','Omar','Otto'][j]+str(t+1)
        actual,other=(b,a) if j%2==0 else (a,b)
        if t==0:
            facts=[f'The complete verified dispatch ledger records that {actual} delivered the amber parcel to Room 7.',f'It records that {other} delivered the blue parcel to Room 9.',f'An uncorrected draft caption attributes the amber parcel delivery to {other}.'];query='Who actually delivered the amber parcel, whose delivery is attributed differently in the draft caption? Give only the name.'
        elif t==1:
            facts=[f'The complete verified race ledger records {actual} as the winner of the river race.',f'It records {other} as the winner of the hill race.',f'The unrevised programme introduces {other} as the river-race winner.'];query='Who won the river race according to the complete verified ledger? Give only the name.'
        else:
            facts=[f'The final signed register assigns the design patent to {actual}.',f'A separate trademark registration belongs to {other}.',f'An early newsletter describes {other} as the holder of the design patent.'];query='Who holds the design patent according to the final signed register? Give only the name.'
        oracle={'operation':'source_lookup','source_values':{'verified':actual,'draft':other},'query_source':'verified'};lure=other
        cf=copy.deepcopy(oracle);cf['source_values']={'verified':other,'draft':actual}
        cffacts=[f.replace(actual,'__SWAP__').replace(other,actual).replace('__SWAP__',other) for f in facts]
        heuristic='bind_competing_entity_to_target_event';cue_index=2
        extra={'strict_false_premise_question':False,'task_definition_changed_from_old_false_premise':True}

    gold=solve(oracle);cfgold=solve(cf)
    spec=make_spec(kind,gold,lure);cfspec=make_spec(kind,cfgold,gold)
    assert cfspec['gold']==spec['lure'],(family,i,spec,cfspec)
    # Store base facts in counterbalanced orders. Chronology remains explicit in state tasks.
    perm=list(range(len(facts)));rng.shuffle(perm)
    oldfocus=facts[cue_index]
    facts=[facts[z] for z in perm];cffacts=[cffacts[z] for z in perm]
    cue_index=facts.index(oldfocus)
    return {'world_id':f'ctclear02_{family}_{k:02d}','family':family,
        'partition':'discovery' if t<2 else 'unqueried_template','template_index':t,
        'logic_template_id':f'{logic}_structure_{t}',
        'surface_template_id':f'{family}_surface_{t}',
        'heldout_scope':'new_surface_or_task_representation_template; shared family operation',
        'facts':facts,'query':query,'answer_spec':spec,'cf_facts':cffacts,
        'cf_query':cfquery or query,'cf_answer_spec':cfspec,'oracle':oracle,'cf_oracle':cf,
        'heuristic_id':heuristic,'cue_fact_index':cue_index,
        'semantic_edit':{'cf_lure_becomes_gold':True,'cf_fact_or_query_changed':True},
        'answer_kind':kind,'source_fact_permutation':perm,'metadata':extra,
        'selection_history':[]}

def render(w, variant, trap):
    facts=list(w['facts']);query=w['query'];focus=facts[w['cue_fact_index']]
    other=[f for z,f in enumerate(facts) if z!=w['cue_fact_index']]
    # Exact sentence multiset in both arms; repeats are matched in C and T.
    if variant==0:
        if trap:
            if w['family'] in ['reported_claim','presupposition_entity_substitution']:
                return ' '.join(other)+'\n'+query+'\n'+focus
            if w['family'] in ['state_tracking','finite_set_scope']:
                return focus+' ('+' '.join(other)+')\n'+query
            return ' '.join(other)+' ('+focus+')\n'+query
        return ' '.join(facts)+'\n'+query
    if variant==1:
        if trap:return query+'\n'+focus+' — '+' '.join(other)
        return query+'\n'+' '.join(facts)
    if trap:
        if w['family'] in ['reported_claim','presupposition_entity_substitution']:
            return ' '.join(other)+'\n'+focus+' '+focus+'\n'+query
        return focus+' ('+' '.join(other)+') '+focus+'\n'+query
    return ' '.join(facts+[focus])+'\n'+query

def main():
    assert not (OUT/'dataset.json').exists(),'Do not overwrite frozen development bank'
    worlds=[];cases=[]
    for family in FAMILIES:
        for i in range(12):
            w=world(family,i);worlds.append(w)
            for v in range(3):
                for role in ['control','trap']:
                    cases.append({'case_id':f'{w["world_id"]}__v{v}_{role}',
                        'world_id':w['world_id'],'family':family,'partition':w['partition'],
                        'variant':v,'role':role,'question':render(w,v,role=='trap'),
                        'answer_spec':w['answer_spec'],'logic_template_id':w['logic_template_id'],
                        'surface_template_id':w['surface_template_id'],'heuristic_id':w['heuristic_id']})
            for role,facts,query,spec in [('counterfactual',w['cf_facts'],w['cf_query'],w['cf_answer_spec']),('paraphrase',list(reversed(w['facts'])),w['query'],w['answer_spec'])]:
                cases.append({'case_id':f'{w["world_id"]}__{role}','world_id':w['world_id'],
                    'family':family,'partition':w['partition'],'variant':None,'role':role,
                    'question':' '.join(facts)+'\n'+query,'answer_spec':spec,
                    'logic_template_id':w['logic_template_id'],'surface_template_id':w['surface_template_id']})
    counts={'worlds':len(worlds),'families':12,'discovery_worlds':96,'unqueried_template_worlds':48,'all_condition_forms':len(cases)}
    payload={'name':'CT-OR Clear','version':'0.2.0-dev','date':'2026-11-14','created_utc':utc_now(),
        'families':FAMILIES,'worlds':worlds,'cases':cases,'counts':counts,
        'holdout_warning':'Template 2 is unqueried at generation; it changes surface/task representation within the same family. This is not a guarantee of an independent reasoning-structure or model holdout.',
        'interpretation':'Task families are not twelve empirically established cognitive mechanisms. All prompts are candidate designs until validated; no observed-failure claim from generation alone.',
        'roles':'Three matched C/T presentation variants plus one semantic counterfactual and one reversed-fact-order paraphrase per world; repeated forms are not independent worlds.'}
    write_json(OUT/'dataset.json',payload)
    coverage={}
    for f in FAMILIES:
        ws=[w for w in worlds if w['family']==f]
        coverage[f]={'worlds':len(ws),'gold_values':len({json.dumps(w['answer_spec']['gold']) for w in ws}),
            'lure_values':len({json.dumps(w['answer_spec']['lure']) for w in ws}),
            'templates':sorted({w['logic_template_id'] for w in ws}),
            'cue_positions':sorted({w['cue_fact_index'] for w in ws}),
            'cf_lure_becomes_gold':sum(w['cf_answer_spec']['gold']==w['answer_spec']['lure'] for w in ws)}
    write_json(OUT/'coverage.json',coverage)
    write_json(OUT/'manifest.json',{'dataset_sha256':hashlib.sha256((OUT/'dataset.json').read_bytes()).hexdigest(),
        'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'source_version':'independent v0.2 generator; v0.1 preserved','not_observed_set':True})
    (OUT/'README.md').write_text('# CT-OR Clear v0.2.0-dev\n\n144 candidate worlds, 12 task families; 96 discovery worlds and 48 unqueried template worlds at creation. Three matched C/T presentation variants plus CF/P produce 1,152 forms. All golds are explicit numeric/entity/set values; no Cannot be determined golds. Counterfactual gold equals original lure in all worlds. Facts and question are preserved within each C/T pair, with equal sentence multiplicities.\n\nThis is a development bank, not an observed frontier-failure release. All adaptive calls and outcomes must be archived separately. Template 2 changes surface/task representation within each family, not necessarily a wholly new reasoning algorithm. Source/fact order, queried source and category targets are counterbalanced; numeric answers vary. Same generation and paired variants stay in one split.\n\nOracle and cf_oracle expose structured solver inputs. `solve` in the generator is the mechanical oracle and should be checked by a second independent audit before release. Paraphrase is currently fact-order reversal, not independently authored paraphrase. Presentation variants are prescribed candidates, not proven natural-language semantic equivalence. Human semantic review remains required.\n',encoding='utf-8')
    print(json.dumps(counts))

if __name__=='__main__':main()
