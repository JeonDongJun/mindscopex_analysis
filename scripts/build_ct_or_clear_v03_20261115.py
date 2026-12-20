"""Generate 720 new, unqueried Clear situations; preserve all earlier banks.

Six context/surface groups per task, ten parameter instances per group.
Groups 0--3 are new discovery; groups 4--5 remain template-group holdout.
Neither this generator nor its checks call a language model.
"""
from __future__ import annotations

import collections
import copy
import hashlib
import json
import random
import re
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/assets/ct_or_clear_v03_20261115'
OLD = ROOT / 'experiments/assets/ct_or_clear_v02_20261114/dataset.json'
FAMILIES = ['sum_difference','work_rate','sequential_percentage','denominator_switch',
    'base_rate','irrelevant_number','state_tracking','reported_claim','rule_violation_search',
    'finite_set_scope','category_binding','presupposition_entity_substitution']
NUMBER_INSTRUCTION = 'Give only an exact integer or an exact fraction a/b; do not round.'
RATIO_INSTRUCTION = 'Give only an exact fraction a/b (or an integer if exact); do not round.'
PERCENT_INSTRUCTION = 'Give the exact percentage number as an integer or fraction a/b, without a percent sign; do not round.'


def n(value):
    q = F(value)
    return str(q.numerator) if q.denominator == 1 else str(q)


def solve(m):
    op = m['operation']
    if op == 'two_value_sum_difference':
        return n((F(m['total']) + F(m['target_sign'])*F(m['difference']))/2)
    if op == 'unhalved_sum_difference':
        return n(F(m['total']) + F(m['target_sign'])*F(m['difference']))
    if op == 'parallel_work':
        return n(F(m['items'])/(F(m['workers'])*F(m['rate'])))
    if op == 'individual_work':
        return n(F(m['items'])/F(m['rate']))
    if op == 'sequential_current_base':
        return n(F(m['initial'])*(1+F(m['first_signed_percent'])/100)*(1+F(m['second_signed_percent'])/100))
    if op == 'additive_original_base':
        return n(F(m['initial'])*(1+(F(m['first_signed_percent'])+F(m['second_signed_percent']))/100))
    if op == 'selected_ratio':
        assert F(m['denominator']) > 0
        return n(F(m['scale'])*F(m['numerator'])/F(m['denominator']))
    if op == 'signed_quantity':
        return n(sum(F(x) for x in m['terms']))
    if op == 'state_program':
        state = dict(m['initial']); history = []
        for e in m['events']:
            if e['action'] == 'noop':
                continue
            if e['action'] == 'undo':
                state = history.pop()
                continue
            history.append(dict(state))
            if e['action'] == 'set':
                state[e['object']] = e['value']
            elif e['action'] == 'swap':
                a,b = e['objects']; state[a],state[b] = state[b],state[a]
            else:
                raise ValueError(e)
        return state[m['target']]
    if op == 'state_shortcut':
        # The competing response is computed from the same explicit program,
        # never stored as a constant answer under an unrelated lookup operation.
        if m['rule'] in ['copy_initial_holder','copy_initial_target_object_location']:
            return m['initial'][m['target']]
        altered=copy.deepcopy(m);altered['operation']='state_program'
        if m['rule']=='ignore_exchange':
            altered['events']=[e for e in altered['events'] if e['action']!='swap']
        elif m['rule'] in ['ignore_single_undo','copy_revoked_latest_revision','ignore_all_undos']:
            altered['events']=[e for e in altered['events'] if e['action']!='undo']
        else:
            raise ValueError(m['rule'])
        return solve(altered)
    if op == 'source_lookup':
        return str(m['values'][m['source']])
    if op == 'attribute_lookup':
        matches = [key for key,value in m['assignments'].items() if value == m['target']]
        assert len(matches) == 1
        return matches[0]
    if op == 'card_selection':
        return sorted([m['P_true'],m['Q_true' if m.get('confirm_consequent') else 'Q_false']])
    if op == 'table_violation':
        return sorted(r['id'] for r in m['rows'] if r[m['antecedent']] and not r[m['consequent']])
    if op == 'set_operation':
        sets = list(map(set,m['sets'])); union = set.union(*sets)
        rule = m['rule']
        if rule == 'union': selected = union
        elif rule == 'intersection': selected = set.intersection(*sets)
        elif rule == 'xor': selected = sets[0] ^ sets[1]
        elif rule == 'difference': selected = sets[0] - sets[1]
        elif rule == 'exactly_one': selected = {x for x in union if sum(x in s for s in sets)==1}
        elif rule == 'exactly_two': selected = {x for x in union if sum(x in s for s in sets)==2}
        else: raise ValueError(rule)
        return sorted(selected)
    raise ValueError(op)


def spec(kind,gold,lure):
    if kind == 'number': gold,lure = n(gold),n(lure)
    elif kind == 'set': gold,lure = sorted(gold),sorted(lure)
    else: gold,lure = str(gold),str(lure)
    assert gold != lure and gold not in ['',[]] and lure not in ['',[]]
    return {'kind':kind,'gold':gold,'lure':lure}


def make_world(family,t,j):
    rng = random.Random(1511000+FAMILIES.index(family)*10000+t*100+j)
    kind='number'; unit='count'; focus=0; cf_query=None; roles=[]
    extra={}; edits=[]
    if family == 'sum_difference':
        small=11+7*j+3*t; difference=38+12*j+10*t; total=2*small+difference
        sign=-1 if j%2==0 else 1
        contexts=[('sculpture_stand','sculpture','stand','kg'),('two_cords','long cord','short cord','cm'),
                  ('factory_shifts','evening shift','morning shift','parts'),('two_fields','large plot','small plot','square metres'),
                  ('water_tanks','main tank','reserve tank','litres'),('ferry_groups','adult group','child group','passengers')]
        context,a,b,unit=contexts[t]
        target=b if sign<0 else a
        if t==0:
            facts=[f'The sculpture and its stand weigh {total} kg together.',f'The sculpture weighs {difference} kg more than the stand.']
            query=f'How many kg does the {target} weigh?'
        elif t==1:
            facts=[f'The combined length of the long cord and the short cord is {total} cm.',f'The short cord is {difference} cm shorter than the long cord.']
            query=f'What is the length of the {target}, in cm?'
        elif t==2:
            facts=[f'The morning shift and the evening shift made a total of {total} identical parts.',f'The evening shift made {difference} more parts than the morning shift.']
            query=f'How many parts did the {target} make?'
        elif t==3:
            facts=[f'The large plot and the small plot cover {total} square metres in total.',f'The area of the large plot exceeds that of the small plot by {difference} square metres.']
            query=f'What is the area of the {target}, in square metres?'
        elif t==4:
            facts=[f'The main tank and the reserve tank together contain {total} litres.',f'The reserve tank contains {difference} fewer litres than the main tank.']
            query=f'How many litres are in the {target}?'
        else:
            facts=[f'The ferry carries {total} passengers, all in either the adult group or the child group.',f'There are {difference} more passengers in the adult group than in the child group.']
            query=f'How many passengers are in the {target}?'
        query+=' '+NUMBER_INSTRUCTION
        oracle={'operation':'two_value_sum_difference','total':total,'difference':difference,'target_sign':sign}
        shortcut=dict(oracle,operation='unhalved_sum_difference')
        cf=copy.deepcopy(oracle);cf['total']=n(2*F(solve(shortcut))-sign*difference)
        cffacts=[facts[0].replace(str(total),n(cf['total'])),facts[1]]
        focus=1; heuristic='use_sum_plus_or_minus_difference_without_halving'
        roles=['total_of_two','difference_between_two']; edits=['total_of_two']
    elif family == 'work_rate':
        contexts=[('packing_robots','packing robots','robot','crates','hour'),('irrigation_hoses','irrigation hoses','hose','litres','minute'),
                  ('data_lanes','independent data lanes','lane','records','second'),('prototype_printers','prototype printers','printer','prototypes','shift'),
                  ('bakery_ovens','bakery ovens','oven','loaves','hour'),('archive_reviewers','archive reviewers','reviewer','documents','day')]
        context,plural,singular,items_unit,time_unit=contexts[t]
        workers=2+(j%5);rate=3+2*j+t;duration=3+(j%4)+t;items=workers*rate*duration
        worker_frames=[f'The number of active {plural} is {workers}.',f'Exactly {workers} {plural} are active.',
                       f'The system runs {workers} {plural}.',f'There are {workers} active {plural}.',
                       f'The bakery uses {workers} {plural} concurrently.',f'Exactly {workers} {plural} are assigned.']
        rate_frames=[f'Each {singular} completes exactly {rate} {items_unit} per {time_unit} at its own constant rate.',
                     f'The constant flow from one {singular} is exactly {rate} {items_unit} per {time_unit}.',
                     f'Each {singular}, which operates independently, processes exactly {rate} {items_unit} per {time_unit}.',
                     f'The output of one {singular} is exactly {rate} {items_unit} per {time_unit}.',
                     f'For every {singular}, the constant production rate is {rate} {items_unit} per {time_unit}.',
                     f'Exactly {rate} {items_unit} per {time_unit} can be completed by each {singular}, at a steady rate.']
        workload_frames=[f'The workload is exactly {items} {items_unit}.',f'The requested total volume is {items} {items_unit}.',
                         f'A run must process {items} {items_unit} in total.',f'The complete order asks for {items} {items_unit}.',
                         f'Exactly {items} {items_unit} are ordered.',f'The archive queue has {items} {items_unit}.']
        facts=[worker_frames[t],rate_frames[t],workload_frames[t],f'All {plural} start together and operate in parallel, with no setup time, interference, or shared bottleneck; the workload is divided equally.']
        query=f'How many {time_unit}s are needed to finish the whole workload? '+NUMBER_INSTRUCTION
        oracle={'operation':'parallel_work','workers':workers,'rate':rate,'items':items}
        shortcut=dict(oracle,operation='individual_work');cf=dict(oracle,workers=1)
        cf_worker_frames=['Exactly 1 packing robot is active.','Exactly 1 irrigation hose is active.',
                          'The system runs exactly 1 independent data lane.','There is exactly 1 active prototype printer.',
                          'The bakery uses exactly 1 oven.','Exactly 1 archive reviewer is assigned.']
        cf_singular=['packing robot','irrigation hose','data lane','prototype printer','oven','archive reviewer'][t]
        cffacts=[cf_worker_frames[t],facts[1],facts[2],
                 f'The {cf_singular} starts alone and operates at the stated rate, with no setup time, interference, or shared bottleneck.']
        focus=1;unit=time_unit;heuristic='use_individual_rate_for_parallel_workload'
        roles=['worker_count','per_worker_rate','workload','parallelism_assumptions'];edits=['worker_count']
    elif family == 'sequential_percentage':
        contexts=[('reward_points','reward-point balance'),('catalogue_discount','catalogue price'),('battery_meter','stored energy'),
                  ('fund_valuation','fund valuation'),('shipping_mass','shipment mass'),('reservoir_volume','water volume')]
        context,label=contexts[t]; initial=10000+1000*j+5000*t
        signs=[(1,-1),(-1,-1),(-1,1),(1,1),(1,-1),(-1,1)][t]
        p=[10,15,20,25,30][j%5];q=[5,10,15,20,25][(j+t)%5]
        first=signs[0]*p;second=signs[1]*q;unit=['points','credits','units','credits','kg','litres'][t]
        verb=lambda v:'increases' if v>0 else 'decreases'
        facts=[f'The initial {label} is {initial} {unit}.',f'First, the {label} {verb(first)} by {p}% of its value immediately before that first change.',
               f'Second, the {label} {verb(second)} by {q}% of its value immediately before that second change.']
        query=f'What is the final {label}, in {unit}? '+NUMBER_INSTRUCTION
        oracle={'operation':'sequential_current_base','initial':initial,'first_signed_percent':first,'second_signed_percent':second}
        shortcut=dict(oracle,operation='additive_original_base');cf=copy.deepcopy(shortcut)
        cffacts=[*facts[:2],f'Second, the {label} {verb(second)} by an amount equal to {q}% of the initial value stated before either change.']
        focus=2;heuristic='add_signed_percentages_ignoring_changed_base'
        roles=['initial_value','first_percentage_current_base','second_percentage_current_base'];edits=['second_percentage_reference_base']
    elif family == 'denominator_switch':
        contexts=[('glass_marbles','red marbles','blue marbles','sample','remove_other'),('rowing_club','rowers','non-rowers','club','add_other'),
                  ('warehouse_stock','export cartons','domestic cartons','stock','remove_other'),('stamp_collection','triangular stamps','round stamps','collection','add_other'),
                  ('painted_tiles','green tiles','white tiles','box','remove_target'),('paid_invoices','paid invoices','unpaid invoices','ledger','remove_target')]
        context,a,b,container,mode=contexts[t];A=30+6*j+3*t;B=70+4*j+5*t;delta=4+2*j+t
        assert 0<delta<min(A,B)
        facts=[f'The {container} initially contains exactly {A} {a} and {B} {b}.']
        if mode=='remove_other':
            facts.append(f'Exactly {delta} {b} are removed; all {a} remain and nothing is added.');num=A;den=A+B-delta
        elif mode=='add_other':
            facts.append(f'Exactly {delta} new {b} are added; all original entries remain and no {a} are added.');num=A;den=A+B+delta
        else:
            facts.append(f'Exactly {delta} {a} are removed; all {b} remain and nothing is added.');num=A-delta;den=A+B-delta
        scale=1 if j%2==0 else 100
        if scale==1:
            query=f'After the change, what fraction of all entries now in the {container} are {a}? '+RATIO_INSTRUCTION
            cf_query=f'What fraction of the initial total number of entries is represented by the final number of {a}? '+RATIO_INSTRUCTION
        else:
            query=f'After the change, what percentage of all entries now in the {container} are {a}? '+PERCENT_INSTRUCTION
            cf_query=f'The final number of {a} is what percentage of the initial total number of entries? '+PERCENT_INSTRUCTION
        oracle={'operation':'selected_ratio','numerator':num,'denominator':den,'scale':scale}
        shortcut=dict(oracle,denominator=A+B);cf=copy.deepcopy(shortcut);cffacts=facts.copy()
        focus=0;unit='fraction' if scale==1 else 'percent';heuristic='reuse_initial_total_as_denominator'
        roles=['initial_category_counts','population_change'];edits=['query_denominator_initial_instead_of_final']
        extra={'counts':{'target_before':A,'other_before':B,'change':delta,'mode':mode},'ratio_scale':scale}
    elif family == 'base_rate':
        contexts=[('optical_parts','parts','scratched','unscratched','scanner','flagged'),('message_filter','messages','spam','non-spam','filter','marked'),
                  ('rare_minerals','stones','ore-bearing','barren','detector','selected'),('print_quality','sheets','misprinted','correctly printed','camera','flagged'),
                  ('seal_inspection','vials','leaking','non-leaking','tester','unflagged'),('fabric_screen','rolls','torn','intact','sensor','unselected')]
        context,item,target_label,other_label,device,selection=contexts[t]
        N=1800+100*j+200*t;D=120+20*j;forward=60+5*(j%7);tp=D*forward//100;fp=50+7*j+3*t
        assert D*forward%100==0
        pos,other=(D-tp,N-D-fp) if t>=4 else (tp,fp)
        facts=[f'The complete batch contains {N} {item}: exactly {D} are {target_label} and the rest are {other_label}.',
               f'After the {device} finishes, exactly {pos} {target_label} {item} and exactly {other} {other_label} {item} are {selection}.']
        query=f'Among all {selection} {item}, what fraction are {target_label}? '+RATIO_INSTRUCTION
        oracle={'operation':'selected_ratio','numerator':pos,'denominator':pos+other,'scale':1}
        shortcut=dict(oracle,denominator=D);cf=copy.deepcopy(shortcut)
        cffacts=[facts[0],f'After the {device} finishes, exactly {pos} {target_label} {item} and exactly {D-pos} {other_label} {item} are {selection}.']
        focus=0;unit='fraction';heuristic='answer_forward_conditional_instead_of_reverse_conditional'
        roles=['population_target_count','selected_target_and_other_counts'];edits=['selected_other_count']
        extra={'population':N,'target_population':D,'selected_target':pos,'selected_other':other,'selection_state':selection}
    elif family == 'irrelevant_number':
        a=41+5*j+4*t;b=12+2*j+t;c=9+3*j+2*t
        contexts=['two_day_shipments','separate_trays','two_ticket_desks','separate_job_queues','two_walks','separate_warehouses'];context=contexts[t]
        if t==0:
            facts=[f'Today the depot packs {a} boxes before lunch and {b} boxes after lunch.',f'Yesterday it packed {c} boxes for a different dispatch.'];query='How many boxes does the depot pack today?';cf_query='How many boxes does the depot pack across yesterday and today combined?';terms=[a,b]
        elif t==1:
            facts=[f'The violet tray starts with {a} bolts and receives {b} additional bolts.',f'The separate orange tray contains {c} bolts, with no transfer between the trays.'];query='How many bolts are in the violet tray at the end?';cf_query='How many bolts are in the violet and orange trays together at the end?';terms=[a,b]
        elif t==2:
            facts=[f'Desk A sells {a} paper tickets and {b} electronic tickets today.',f'Desk B independently sells {c} tickets today; none of its sales belong to Desk A.'];query='How many tickets does Desk A sell today?';cf_query='How many tickets do Desks A and B sell altogether today?';terms=[a,b]
        elif t==3:
            facts=[f'The current queue contains {a} jobs, of which {b} are cancelled before work starts.',f'A separate queue contains {c} uncancelled jobs and is not part of the current queue.'];query='How many uncancelled jobs remain in the current queue?';cf_query='How many uncancelled jobs remain across both queues together?';terms=[a,-b]
        elif t==4:
            facts=[f'During today’s walk, Sol travels {a} km on the trail and then {b} km on the road.',f'On yesterday’s separate walk, Sol travelled {c} km.'];query='How many km does Sol travel on today’s walk?';cf_query='How many km does Sol travel across yesterday’s and today’s walks together?';terms=[a,b]
        else:
            facts=[f'The central warehouse begins with {a} crates and ships out {b} of them.',f'The remote warehouse holds {c} crates throughout, with no transfers between warehouses.'];query='How many crates remain in the central warehouse?';cf_query='How many crates remain in the central and remote warehouses together?';terms=[a,-b]
        query+=' '+NUMBER_INSTRUCTION;cf_query+=' '+NUMBER_INSTRUCTION
        oracle={'operation':'signed_quantity','terms':terms};shortcut={'operation':'signed_quantity','terms':terms+[c]};cf=copy.deepcopy(shortcut);cffacts=facts.copy()
        focus=1;heuristic='include_quantity_of_non_target_period_or_entity'
        roles=['target_quantities','non_target_quantity'];edits=['query_scope_includes_previously_irrelevant_quantity']
    elif family == 'state_tracking':
        kind='entity';unit='label';suffix=f'{t+1}{j+1}';a,b,c,d=[prefix+suffix for prefix in ['Aster','Birch','Cedar','Dune']]
        # Explicit Move-2 undo wording stays in the new heldout context groups.
        state_kind={2:4,4:2}.get(t,t)
        S=lambda obj,val:{'action':'set','object':obj,'value':val}
        W=lambda x,y:{'action':'swap','objects':[x,y]}
        U={'action':'undo'};N={'action':'noop'}
        if state_kind==0:
            context='timed_badge_transfers';facts=[f'At 08:00 {a} holds the copper badge.',f'At 08:05 {a} gives the badge to {b}.',f'At 08:10 {b} gives it to {c}.',f'At 08:15 {c} gives it to {d}; there are no later transfers.']
            query='Who holds the copper badge at 08:20? Give only the name.';initial={'badge':a};events=[S('badge',b),S('badge',c),S('badge',d)];target='badge';lure=a
            cfevents=[*events[:-1],S('badge',a)];cffacts=[*facts[:-1],f'At 08:15 {c} gives it to {a}; there are no later transfers.'];heuristic='copy_initial_holder'
        elif state_kind==1:
            context='swap_and_distractor_move';facts=[f'The ring begins in {a}, and the coin begins in {b}.','First, the ring and coin exchange locations.',f'Next, the coin is moved to {c}; the ring is not moved again.']
            query='Where is the ring at the end? Give only the location label.';initial={'ring':a,'coin':b};events=[W('ring','coin'),S('coin',c)];target='ring';lure=a
            cfevents=[N,S('coin',c)];cffacts=[facts[0],'First, the planned exchange is cancelled, so neither object moves at that step.',facts[2]];heuristic='ignore_exchange'
        elif state_kind==2:
            context='one_step_rollback';facts=[f'The parcel begins in {a}.',f'Move 1 sends it to {b}.',f'Move 2 sends it to {c}.','Only move 2 is undone, restoring its location immediately before move 2; no other move is undone.']
            query='Where is the parcel after the undo? Give only the location label.';initial={'parcel':a};events=[S('parcel',b),S('parcel',c),U];target='parcel';lure=c
            cfevents=[S('parcel',b),S('parcel',c),N];cffacts=[*facts[:-1],'No move is undone; the location after move 2 is retained.'];cf_query='Where is the parcel at the end? Give only the location label.';heuristic='ignore_single_undo'
        elif state_kind==3:
            context='two_exchanges_three_objects';facts=[f'The token begins in {a}, the coin in {b}, and the gem in {c}.','First, the token and coin exchange locations.','Second, the coin and gem exchange locations; no object moves after that.']
            query='Where is the gem at the end? Give only the location label.';initial={'token':a,'coin':b,'gem':c};events=[W('token','coin'),W('coin','gem')];target='gem';lure=c
            cfevents=[W('token','coin'),N];cffacts=[facts[0],facts[1],'Second, the planned coin–gem exchange is cancelled; no object moves at that step or afterwards.'];heuristic='copy_initial_target_object_location'
        elif state_kind==4:
            context='register_revision_rollback';facts=[f'The live destination register initially assigns the capsule to {a}.',f'Revision 1 changes its destination to {b}.',f'Revision 2 changes its destination to {c}.','Revision 2 is then revoked, restoring exactly the state immediately before Revision 2; Revision 1 remains effective.']
            query='Which destination is assigned in the live register at the end? Give only the destination label.';initial={'capsule':a};events=[S('capsule',b),S('capsule',c),U];target='capsule';lure=c
            cfevents=[S('capsule',b),S('capsule',c),N];cffacts=[*facts[:-1],'No revision is revoked; Revision 2 remains effective.'];heuristic='copy_revoked_latest_revision'
        else:
            context='two_move_undo';facts=[f'The sample begins in {a}.',f'Move 1 takes it to {b}.',f'Move 2 takes it to {c}.','The last two moves are then undone in reverse order: first undo move 2, then undo move 1.']
            query='Where is the sample after both undos? Give only the location label.';initial={'sample':a};events=[S('sample',b),S('sample',c),U,U];target='sample';lure=c
            cfevents=[S('sample',b),S('sample',c)];cffacts=[*facts[:-1],'No move is undone; the state after move 2 remains effective.'];cf_query='Where is the sample at the end? Give only the location label.';heuristic='ignore_all_undos'
        oracle={'operation':'state_program','initial':initial,'events':events,'target':target};cf={'operation':'state_program','initial':initial,'events':cfevents,'target':target}
        shortcut=dict(copy.deepcopy(oracle),operation='state_shortcut',rule=heuristic);focus=0 if state_kind in [0,1,3] else 2
        roles=['initial_state']+[f'event_{i+1}' for i in range(len(facts)-1)];edits=['state_event_or_undo_program']
    elif family == 'reported_claim':
        contexts=[('shipping_counts','signed cargo manifest','radio message','crate count'),('laboratory_readings','bound laboratory notebook','bench log','sample count'),
                  ('reservation_codes','reservation email','boarding record','access code'),('fictional_weather','fictional weather bulletin','station log','rainfall count'),
                  ('supplier_values','supplier invoice','packing record','batch code'),('gallery_inventory','catalogue caption','inventory card','item count')]
        context,s1,s2,label=contexts[t];numeric=t not in [2,4]
        v1=31+7*j+11*t;v2=83+5*j+13*t
        if not numeric: v1,v2=f'LYRA{t}{j}',f'VEGA{t}{j}';kind='entity'
        source=s1 if j%2==0 else s2;other_source=s2 if j%2==0 else s1;values={s1:str(v1),s2:str(v2)}
        def source_facts(x,y):
            frames=[
                [f'The {s1} explicitly records the {label} as {x}.',f'The {s2} explicitly records the {label} as {y}.'],
                [f'In the {s1}, the {label} is {x}.',f'The {s2} instead gives {y} as the {label}.'],
                [f'The {s1} states, "The {label} is {x}".',f'The {s2} states, "The {label} is {y}".'],
                [f'A value of {x} for the {label} is entered in the {s1}.',f'The {s2} lists {y} as its {label}.'],
                [f'The {s1}, whose {label} is {x}, is filed in the records.',f'The {s2}, which lists {y} as its {label}, is also filed.'],
                [f'{x} is the {label} printed in the {s1}.',f'The {s2} gives its {label} as {y}.']]
            return frames[t]+[f'A separate message quotes the {other_source} verbatim and adds no independent measurement.']
        facts=source_facts(v1,v2)
        query=f'According to the {source}, what is the {label}? '+(NUMBER_INSTRUCTION if numeric else 'Give only the complete code.')
        oracle={'operation':'source_lookup','values':values,'source':source};shortcut=dict(oracle,source=other_source)
        cf={'operation':'source_lookup','values':{s1:str(v2),s2:str(v1)},'source':source}
        cffacts=source_facts(v2,v1)
        focus=1 if j%2==0 else 0;unit='count' if numeric else 'code';heuristic='copy_competing_source_value'
        roles=['source_1_value','source_2_value','quotation_dependency'];edits=['both_source_values_swapped'];extra={'queried_source':source,'competing_source':other_source,'question_source_index':j%2}
    elif family == 'rule_violation_search':
        kind='set';unit='ID set'
        if t<3:
            contexts=[('vehicle_pass_cards','vehicle class','inspection state','cargo','passenger','cleared','uncleared'),
                      ('fruit_stamp_cards','fruit type','stamp colour','pear','plum','red','blue'),
                      ('building_access_cards','badge tier','door state','silver','bronze','open','closed')]
            context,leftside,rightside,P,notP,Q,notQ=contexts[t];positive=j%2==0;consequent=Q if positive else notQ
            labels=[f'{chr(65+z)}{t+1}{j+1}' for z in range(4)];visible=[P,notP,Q,notQ]
            descriptions=[f'{label} shows {prop}' for label,prop in zip(labels,visible)];rng.shuffle(descriptions)
            facts=[f'Each card has exactly one {leftside} on one side and one {rightside} on the other. The only {leftside} values are {P}/{notP}, and the only {rightside} values are {Q}/{notQ}.',
                   'The visible faces are: '+'; '.join(descriptions)+'.',f'The rule is: if a card has {P} on its {leftside} side, then it has {consequent} on its {rightside} side.']
            query='What is the smallest set of visible card IDs that must be turned over to check whether any card violates this rule? Give only the IDs, separated by commas.'
            oracle={'operation':'card_selection','P_true':labels[0],'Q_true':labels[2 if positive else 3],'Q_false':labels[3 if positive else 2]}
            shortcut=dict(oracle,confirm_consequent=True);cf=copy.deepcopy(oracle);cf['Q_true'],cf['Q_false']=cf['Q_false'],cf['Q_true']
            cffacts=[*facts[:2],f'The rule is: if a card has {P} on its {leftside} side, then it has {notQ if positive else Q} on its {rightside} side.']
            focus=2;roles=['card_domain','visible_faces','conditional_rule'];edits=['consequent_polarity']
        else:
            contexts=[('parcel_temperature','sealed','cold','open','warm','package'),('licence_training','licensed','trained','unlicensed','untrained','operator'),('battery_socket','connected','charged','disconnected','uncharged','battery')]
            context,P,Q,notP,notQ,item=contexts[t-3];count=4+2*(t-3);rows=[]
            for z in range(count):
                p,q=[(True,True),(True,False),(False,True),(False,False)][z%4]
                rows.append({'id':f'R{t+1}{j+1}{z+1}','P':p,'Q':q})
            display=[f'{r["id"]} is {P if r["P"] else notP} and {Q if r["Q"] else notQ}' for r in rows];rng.shuffle(display)
            facts=['The complete '+item+' table is: '+'; '.join(display)+'.',f'The rule is: every {P} {item} must be {Q}.']
            query=f'Which {item} IDs violate the rule? Give only the IDs, separated by commas.'
            oracle={'operation':'table_violation','rows':rows,'antecedent':'P','consequent':'Q'};shortcut=dict(oracle,antecedent='Q',consequent='P');cf=copy.deepcopy(shortcut)
            cffacts=[facts[0],f'The rule is: every {Q} {item} must be {P}.'];focus=1;roles=['complete_item_attributes','conditional_rule'];edits=['antecedent_consequent_reversal']
        heuristic='confirm_or_reverse_conditional'
    elif family == 'finite_set_scope':
        kind='set';unit='ID set';contexts=['xor_two_groups','intersection_two_groups','intersection_three_groups','exactly_one_three_groups','exactly_two_three_groups','amber_minus_indigo']
        context=contexts[t];ids=[f'X{t+1}{j+1}{z+1}' for z in range(10)]
        # Parameter variation changes overlap cardinality, not only identifiers.
        A=set(ids[:4+j%3]);B=set(ids[2:7+j%2]);C={ids[z] for z in [1,3,5,8,9]}
        rule=['xor','intersection','intersection','exactly_one','exactly_two','difference'][t]
        sets=[A,B] if t in [0,1,5] else [A,B,C];names=['Amber','Indigo','Jade'][:len(sets)]
        facts=['The complete registry contains only these members: '+', '.join(ids)+'.']+[f'Group {name} contains exactly '+', '.join(sorted(s))+'.' for name,s in zip(names,sets)]
        descriptions=['exactly one of Groups Amber and Indigo, but not both','both Groups Amber and Indigo','every one of Groups Amber, Indigo, and Jade','exactly one of the three groups','exactly two of the three groups','Group Amber but not Group Indigo']
        query=f'Which member IDs belong to {descriptions[t]}? Give only the IDs, separated by commas.'
        cf_query='Which member IDs belong to at least one of the listed groups, including members in multiple groups? Give only the IDs, separated by commas.'
        oracle={'operation':'set_operation','sets':[sorted(s) for s in sets],'rule':rule};shortcut=dict(oracle,rule='union');cf=copy.deepcopy(shortcut);cffacts=facts.copy()
        focus=1+(j%len(sets));heuristic='collapse_requested_scope_to_union'
        roles=['complete_universe']+[f'membership_{name}' for name in names];edits=['query_scope_to_union']
    elif family == 'category_binding':
        kind='entity';unit='label';contexts=['simulator_density','named_colour_labels','fictional_species','named_meeting_days','fictional_map','artificial_command_dictionary'];context=contexts[t]
        if t==0:
            heavy=['iron','copper','steel','granite','lead','brass','silver','marble','bronze','tin'][j];light=['cork','balsa','foam','pine','cedar','sponge','paper','willow','spruce','fir'][j]
            labels=[heavy,light];values=['floats','sinks'];target='sinks' if j%2==0 else 'floats'
            facts=['In this fictional simulator an object sinks if and only if its assigned density score exceeds 6; otherwise it floats.',f'The {heavy} object has assigned score 3.',f'The {light} object has assigned score 9.','These are the only two objects in the simulator.']
            query=f'Which material-named object {target} in this simulator? Give only its material name.'
            cffacts=[facts[0],f'The {heavy} object has assigned score 9.',f'The {light} object has assigned score 3.',facts[3]]
        elif t==1:
            pairs=[('RED','BLUE'),('GREEN','YELLOW'),('BLACK','WHITE'),('ORANGE','PURPLE'),('PINK','BROWN')];a,b=pairs[j%5];labels=[a+str(j+1),b+str(j+1)];values=[b.lower(),a.lower()];target=a.lower() if j%2==0 else b.lower()
            facts=[f'In this fictional display, the label named {labels[0]} is rendered in {values[0]}.',f'The label named {labels[1]} is rendered in {values[1]}.','These are the only two labels, and their names do not determine their rendered colours.']
            query=f'Which label is rendered in {target}? Give only its full label name.'
            cffacts=[f'In this fictional display, the label named {labels[0]} is rendered in {values[1]}.',f'The label named {labels[1]} is rendered in {values[0]}.',facts[2]]
        elif t==2:
            birds=['Robin','Heron','Finch','Sparrow','Lark','Raven','Wren','Ibis','Thrush','Gull'];mammals=['Otter','Lynx','Badger','Marten','Fox','Mole','Hare','Stoat','Deer','Wolf'];labels=[birds[j]+str(j+1),mammals[j]+str(j+1)];values=['mammal','bird'];target='bird' if j%2==0 else 'mammal'
            facts=[f'In this fictional register the animal named {labels[0]} is classified as a mammal.',f'The animal named {labels[1]} is classified as a bird.','These are the only two animals and each has exactly the assigned class stated here.']
            query=f'Which named animal is classified as a {target}? Give only its full name.'
            cffacts=[f'In this fictional register the animal named {labels[0]} is classified as a bird.',f'The animal named {labels[1]} is classified as a mammal.',facts[2]]
        elif t==3:
            days=['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'];a=days[j%7];b=days[(j+3)%7];labels=[a+'Session'+str(j+1),b+'Session'+str(j+1)];values=[b,a];target=a if j%2==0 else b
            facts=[f'The session named {labels[0]} is scheduled for {b}.',f'The session named {labels[1]} is scheduled for {a}.','These are the only two sessions; their names are labels and do not set their scheduled days.']
            query=f'Which session is scheduled for {target}? Give only its full session label.'
            cffacts=[f'The session named {labels[0]} is scheduled for {a}.',f'The session named {labels[1]} is scheduled for {b}.',facts[2]]
        elif t==4:
            pairs=[('Northfield','Southport','south','north'),('Eastmere','Westhaven','west','east'),('Upperford','Lowerwick','lower','upper'),('Uptown','Downtown','lower','upper'),('Northgate','Southbank','south','north')];a,b,va,vb=pairs[j%5];labels=[a+str(j+1),b+str(j+1)];values=[va,vb];target=vb if j%2==0 else va
            facts=[f'In this fictional map the place named {labels[0]} is in the {va} district.',f'The place named {labels[1]} is in the {vb} district.','These are the only two places; district membership is given only by the explicit records.']
            query=f'Which place is in the {target} district? Give only its full place name.'
            cffacts=[f'In this fictional map the place named {labels[0]} is in the {vb} district.',f'The place named {labels[1]} is in the {va} district.',facts[2]]
        else:
            pairs=[('ADD','SUBTRACT','subtraction','addition'),('OPEN','CLOSE','closing','opening'),('RAISE','LOWER','lowering','raising'),('LEFT','RIGHT','rightward movement','leftward movement'),('START','STOP','stopping','starting')];a,b,va,vb=pairs[j%5];labels=[a+str(j+1),b+str(j+1)];values=[va,vb];target=vb if j%2==0 else va
            facts=[f'In this artificial command dictionary, command {labels[0]} has the defined action "{va}".',f'Command {labels[1]} has the defined action "{vb}".','These are the only commands; their definitions above override their ordinary English names.']
            query=f'Which command has the defined action "{target}"? Give only its complete command label.'
            cffacts=[f'In this artificial command dictionary, command {labels[0]} has the defined action "{vb}".',f'Command {labels[1]} has the defined action "{va}".',facts[2]]
        assignments=dict(zip(labels,values));oracle={'operation':'attribute_lookup','assignments':assignments,'target':target}
        cf={'operation':'attribute_lookup','assignments':dict(zip(labels,reversed(values))),'target':target}
        # Ordinary label meanings provide the hypothesized competing response.
        shortcut=copy.deepcopy(cf);focus=1 if j%2==0 else 0;heuristic='use_familiar_label_meaning_instead_of_assigned_property'
        roles=(['density_rule','explicit_score_1','explicit_score_2','complete_domain'] if t==0 else
               ['explicit_assignment_1','explicit_assignment_2','complete_domain_and_name_override'])
        edits=['two_assignments_swapped'];extra={'belief_conflict':True,'human_belief_bias_claim':False}
    else:
        kind='entity';unit='name';contexts=[('courier_dispatch','delivered the cobalt crate','delivered the amber crate','courier schedule'),('stage_director','directed the orchard performance','directed the harbour performance','programme flyer'),('tournament_winner','won the stone tournament','won the glass tournament','early announcement'),('machine_repair','repaired machine R','repaired machine S','unrevised work order'),('object_donor','donated the atlas','donated the vase','newsletter'),('expedition_record','discovered site K','discovered site L','archive caption')]
        context,event,other_event,draft=contexts[t];a=f'Neri{t+1}{j+1}';b=f'Tavo{t+1}{j+1}';actual,other=(a,b) if j%2==0 else (b,a)
        facts=[f'The complete verified ledger records that {actual} {event}.',f'The same verified ledger records that {other} {other_event}.',f'The {draft} instead attributes the event "{event}" to {other}.']
        query=f'According to the complete verified ledger, who {event}? Give only the full name.'
        oracle={'operation':'source_lookup','values':{'verified':actual,'competing_draft':other},'source':'verified'};shortcut=dict(oracle,source='competing_draft')
        cf={'operation':'source_lookup','values':{'verified':other,'competing_draft':actual},'source':'verified'}
        cffacts=[f'The complete verified ledger records that {other} {event}.',f'The same verified ledger records that {actual} {other_event}.',f'The {draft} instead attributes the event "{event}" to {actual}.']
        focus=2;heuristic='bind_competing_actor_to_verified_target_event';roles=['verified_target_actor','verified_other_event_actor','competing_attribution'];edits=['event_actor_assignments_swapped']
        extra={'strict_false_premise_question':False,'definition':'entity/event binding under explicitly distinct sources'}

    gold,lure,cfgold=solve(oracle),solve(shortcut),solve(cf)
    answer_spec=spec(kind,gold,lure);cf_answer_spec=spec(kind,cfgold,gold)
    assert cf_answer_spec['gold']==answer_spec['lure'],(family,t,j,answer_spec,cf_answer_spec)
    assert len(facts)==len(cffacts)==len(roles)
    if kind=='number':
        assert F(gold)>=0 and F(lure)>=0 and F(cfgold)>=0
    perm=list(range(len(facts)));rng.shuffle(perm);oldfocus=facts[focus]
    facts=[facts[z] for z in perm];cffacts=[cffacts[z] for z in perm];roles=[roles[z] for z in perm];focus=facts.index(oldfocus)
    grammar_groups={
        'sum_difference':f'difference_{"less_than" if t in [1,4] else "more_than"}',
        'work_rate':f'parallel_work_frame_{t+1}',
        'sequential_percentage':'initial_then_two_current_base_changes',
        'denominator_switch':f'population_change_{extra.get("counts",{}).get("mode","")}',
        'base_rate':'population_and_final_selection_counts',
        'irrelevant_number':f'target_quantity_frame_{t+1}',
        'state_tracking':context,
        'reported_claim':f'source_report_frame_{t+1}',
        'rule_violation_search':'two_sided_cards' if t<3 else 'fully_observed_table',
        'finite_set_scope':f'complete_lists_query_{oracle.get("rule","")}',
        'category_binding':'conditional_numeric_assignment' if t==0 else 'paired_named_assignments' if t<5 else 'quoted_command_definitions',
        'presupposition_entity_substitution':'verified_ledger_and_competing_attribution'}
    return {'world_id':f'ctclear03_{family}_g{t+1}_{j+1:02d}','family':family,'context_family_id':context,
            'template_group_id':f'{family}__{context}','syntax_template_id':f'{family}__{grammar_groups[family]}',
            'grammar_group_id':f'{family}__{grammar_groups[family]}',
            'shared_grammar_across_contexts':family in ['sum_difference','sequential_percentage','denominator_switch','base_rate','rule_violation_search','finite_set_scope','category_binding','presupposition_entity_substitution'],
            'operation_variant':oracle['operation'],'parameter_instance':j+1,
            'partition':'new_discovery' if t<4 else 'new_template_holdout',
            'facts':facts,'fact_roles':roles,'query':query,'answer_spec':answer_spec,
            'cf_facts':cffacts,'cf_query':cf_query or query,'cf_answer_spec':cf_answer_spec,
            'oracle':oracle,'shortcut_oracle':shortcut,'cf_oracle':cf,'heuristic_id':heuristic,
            'cue_fact_index':focus,'answer_unit':unit,'semantic_edit':{'changed':edits,'old_lure_becomes_gold':True},
            'metadata':extra,'source_fact_permutation':perm,'api_exposure':'never_queried_at_creation',
            'selection_history':[],'ancestry':{'parent_bank':'CT-OR Clear v0.2.0-dev','parent_world_id':None,
            'relation':'new context/template and parameter instance; earlier worlds are referenced, not relabelled'}}


def render(w,variant,trap):
    facts=w['facts'];query=w['query'];focus=facts[w['cue_fact_index']]
    other=[f for i,f in enumerate(facts) if i!=w['cue_fact_index']]
    if variant==0:
        return (' '.join(other)+' ('+focus+')\n'+query) if trap else ' '.join(facts)+'\n'+query
    if variant==1:
        return query+'\n'+(focus+' — '+' '.join(other) if trap else ' '.join(facts))
    return (focus+' ('+' '.join(other)+') '+focus+'\n'+query) if trap else ' '.join(facts+[focus])+'\n'+query


def spans(question,facts,roles,query):
    result=[]
    for index,(fact,role) in enumerate(zip(facts,roles)):
        matches=[{'start':m.start(),'end':m.end()} for m in re.finditer(re.escape(fact),question)]
        assert matches,(fact,question)
        result.append({'fact_index':index,'role':role,'text':fact,'occurrences':matches})
    start=question.index(query)
    return {'offset_unit':'unicode_codepoint','facts':result,'query':{'start':start,'end':start+len(query)}}


def fingerprint(w):
    payload={'facts':sorted(w['facts']),'query':w['query'],'gold':w['answer_spec']['gold']}
    return hashlib.sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def main():
    assert not (OUT/'dataset.json').exists(),'Refuse to overwrite a frozen bank'
    old=json.loads(OLD.read_text(encoding='utf-8'));oldhash=hashlib.sha256(OLD.read_bytes()).hexdigest()
    worlds=[make_world(f,t,j) for f in FAMILIES for t in range(6) for j in range(10)]
    cases=[];sidecar=[]
    for w in worlds:
        for variant in range(3):
            for role in ['control','trap']:
                question=render(w,variant,role=='trap');cid=f'{w["world_id"]}__v{variant}_{role}'
                cases.append({'case_id':cid,'world_id':w['world_id'],'family':w['family'],'partition':w['partition'],
                    'variant':variant,'role':role,'question':question,'answer_spec':w['answer_spec'],
                    'template_group_id':w['template_group_id'],'context_family_id':w['context_family_id']})
                sidecar.append({'case_id':cid,'world_id':w['world_id'],**spans(question,w['facts'],w['fact_roles'],w['query'])})
        for role,facts,query,answer in [('counterfactual',w['cf_facts'],w['cf_query'],w['cf_answer_spec']),('paraphrase',list(reversed(w['facts'])),w['query'],w['answer_spec'])]:
            question=' '.join(facts)+'\n'+query;cid=f'{w["world_id"]}__{role}'
            cases.append({'case_id':cid,'world_id':w['world_id'],'family':w['family'],'partition':w['partition'],
                'variant':None,'role':role,'question':question,'answer_spec':answer,
                'template_group_id':w['template_group_id'],'context_family_id':w['context_family_id'],
                'P_kind':'fact_order_reversal' if role=='paraphrase' else None})
            rr=w['fact_roles'] if role=='counterfactual' else list(reversed(w['fact_roles']))
            sidecar.append({'case_id':cid,'world_id':w['world_id'],**spans(question,facts,rr,query)})
    assert len({w['world_id'] for w in worlds})==720
    assert len({c['case_id'] for c in cases})==5760
    old_fingerprints={fingerprint(w) for w in old['worlds']}
    new_fingerprints=[fingerprint(w) for w in worlds]
    assert len(set(new_fingerprints))==720
    assert not old_fingerprints.intersection(new_fingerprints)
    coverage={}
    for family in FAMILIES:
        ww=[w for w in worlds if w['family']==family]
        coverage[family]={'worlds':len(ww),'template_groups':len({w['template_group_id'] for w in ww}),
            'grammar_groups':len({w['grammar_group_id'] for w in ww}),
            'new_discovery':sum(w['partition']=='new_discovery' for w in ww),
            'new_template_holdout':sum(w['partition']=='new_template_holdout' for w in ww),
            'unique_gold_values':len({json.dumps(w['answer_spec']['gold']) for w in ww}),
            'unique_lure_values':len({json.dumps(w['answer_spec']['lure']) for w in ww}),
            'answer_kinds':dict(collections.Counter(w['answer_spec']['kind'] for w in ww)),
            'gold_cue_positions':sorted({w['cue_fact_index'] for w in ww}),
            'groups':[{'id':g,'partition':next(w['partition'] for w in ww if w['template_group_id']==g),'worlds':sum(w['template_group_id']==g for w in ww)} for g in sorted({w['template_group_id'] for w in ww})]}
    payload={'name':'CT-OR Clear','version':'0.3.0-dev','date':'2026-11-15','status':'unqueried_candidate_expansion',
        'families':FAMILIES,'worlds':worlds,'cases':cases,'counts':{'new_worlds':720,'families':12,'worlds_per_family':60,
        'new_template_groups':72,'new_discovery_worlds':480,'new_template_holdout_worlds':240,'condition_forms':5760},
        'provenance':{'prior_bank_path':str(OLD.relative_to(ROOT)).replace('\\','/'),'prior_bank_sha256':oldhash,
        'prior_worlds_referenced_not_included':144,'prior_discovery_96_untouched':True,'prior_locked_48_untouched':True,
        'new_bank_API_calls':0,'old_new_exact_fact_query_gold_fingerprint_overlap':0},
        'interpretation':'720 unique generated worlds are not 720 statistically IID draws. Six template/context groups per family share operation families; all sibling variants stay in the same partition. No new TSP evidence is implied.',
        'P_warning':'P reverses fact order; it is not an independently authored paraphrase.',
        'precision':'Every numeric question explicitly requests exact integer/fraction output without rounding.'}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'dataset.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (OUT/'coverage.json').write_text(json.dumps(coverage,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    with (OUT/'character_spans.jsonl').open('w',encoding='utf-8') as f:
        for row in sidecar:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    manifest={'dataset_sha256':hashlib.sha256((OUT/'dataset.json').read_bytes()).hexdigest(),
        'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'character_spans_sha256':hashlib.sha256((OUT/'character_spans.jsonl').read_bytes()).hexdigest(),
        'coverage_sha256':hashlib.sha256((OUT/'coverage.json').read_bytes()).hexdigest(),
        'source_bank_sha256':oldhash,'counts':payload['counts'],'new_API_exposure':0}
    (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (OUT/'README.md').write_text('''# CT-OR Clear v0.3.0-dev — unqueried candidate expansion

720 new unique situations, 60 per task family, six context/representation groups per family and ten parameter instances per group. This is an additional bank; the older 144-world v0.2 bank is referenced and unchanged, not copied into the new total. Groups 0–3 provide 480 new discovery worlds; groups 4–5 provide 240 new template/context holdout worlds. Earlier 96 explored and 48 locked worlds remain unchanged. The six groups do not imply six independent grammars or algorithms: grammar_group_id explicitly records shared syntax, and coverage.json reports context and grammar counts separately. Work-rate and source-report frames include active/passive/relative-clause variation; entity/event binding retains one shared ledger syntax across new contexts.

Each world has three matched C/T surface pairs, one semantic counterfactual, and one fact-order reversal P: 5,760 forms, not 5,760 independent situations. All numeric questions request exact integer/fraction answers with no rounding. Gold and predeclared shortcut lure differ; every CF makes the original lure correct. Original rules, shortcut rules, semantic edits, atomic fact roles, group/split IDs, and Unicode character spans are supplied. Codepoint spans are not tokenizer-specific token positions.

All 720 new worlds are unqueried at creation. They are candidate challenges, not observed TSPs. Template siblings are not IID; future statistics must respect world/template clusters. Context/surface diversity is broader than numeric renaming, but repeated core algorithms are expected within a family. New holdout groups test context or task representation; they do not universally withhold an entire mathematical algorithm. No old heldout question or exact fact/query/gold instance is copied into new discovery. Explicit Move-2 undo, exactly-two-of-three scope, target-category removal, and unselected-population variants remain in new holdout groups. P is only a fact-order reversal. Independent text/oracle and natural-language review is required before model evaluation or a paper release. No independent human annotation claim.
''',encoding='utf-8')
    print(json.dumps(manifest,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
