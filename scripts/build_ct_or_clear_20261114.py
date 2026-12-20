"""Solver-backed clear-answer CT-OR development bank; never overwrites old releases."""
from __future__ import annotations
import hashlib,json,sys
from fractions import Fraction as F
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.openrouter_common import write_json,utc_now
OUT=ROOT/'experiments/assets/ct_or_clear_20261114'
FAMILIES=['sum_difference','work_rate','sequential_percentage','denominator_switch','base_rate','irrelevant_number','state_tracking','reported_claim','rule_violation_search','finite_set_scope','category_binding','presupposition_entity_substitution']
def n(x):
    x=F(x);return str(x.numerator) if x.denominator==1 else str(x)
def numeric(gold,lure):return {'kind':'number','gold':n(gold),'lure':n(lure)}
def entity(gold,lure):return {'kind':'entity','gold':str(gold),'lure':str(lure)}
def aset(gold,lure):return {'kind':'set','gold':sorted(gold),'lure':sorted(lure)}
def world(family,i):
    k=i+1;meta={};cfquery=None
    if family=='sum_difference':
        a=['lamp','jacket','tablet','chair','camera','suitcase','rug','watch'][i];b=['cable','cap','cover','mat','strap','tag','pad','case'][i]
        d=[100,80,200,60,300,120,160,240][i];r=[8,12,14,18,22,26,32,38][i];total=d+r
        facts=[f'A {a} and a {b} cost {total} credits in total.',f'The {a} costs {d} credits more than the {b}.']
        query=f'How many credits does the {b} cost? Give only the number.';spec=numeric(F(r,2),r)
        cffacts=[facts[0].replace(str(total),str(d+2*r)),facts[1]];cfspec=numeric(r,F(r,2));meta={'total':total,'difference':d,'solver':'(total-difference)/2'}
    elif family=='work_rate':
        a=[3,4,5,6,7,8,9,11][i];t=[7,9,11,13,17,19,23,29][i];m=[4,5,6,7,8,9,10,12][i];workers=a*m
        facts=[f'{a} identical printers produce {a} posters in {t} minutes.',f'Each printer works independently at the same constant rate; jobs can run in parallel.',f'The new order is {workers} posters using {workers} of these printers.']
        query='How many minutes does the new order take? Give only the number.';spec=numeric(t,t*m)
        cffacts=[facts[0],facts[1],f'The new order is {workers} posters using {a} of these printers.'];cfspec=numeric(t*m,t);meta={'printers_base':a,'items_base':a,'time':t,'printers_new':workers,'items_new':workers,'solver':'time*items_new*printers_base/(items_base*printers_new)'}
    elif family=='sequential_percentage':
        x=[800,1200,1600,2000,2400,3200,4000,4800][i];p=[25,50,25,50,25,50,25,50][i];back=F(100*p,100+p)
        facts=[f'The starting account balance is {x} credits.',f'First the balance increases by {p}% of the balance immediately before that increase.',f'Then the balance decreases by {p}% of the balance immediately before that decrease.']
        query='What is the final balance in credits? Give only the number.';spec=numeric(F(x)*(1+F(p,100))*(1-F(p,100)),x)
        cffacts=[facts[0],facts[1],f'Then the balance decreases by {n(back)}% of the balance immediately before that decrease.'];cfspec=numeric(x,F(spec['gold']));meta={'initial':x,'up_percent':p,'down_percent':p,'solver':'initial*(1+up/100)*(1-down/100)'}
    elif family=='denominator_switch':
        total=[100,120,160,200,240,300,400,500][i];r=total//5;removed=total//5
        facts=[f'A sealed sample initially contains {r} red beads and {total-r} blue beads.',f'Exactly {removed} blue beads are removed and no beads are added.',f'No red beads are removed.']
        query='After removal, what percentage of the remaining beads are red? Give only the number, without a percent sign.';spec=numeric(F(100*r,total-removed),F(100*r,total))
        cffacts=[facts[0],'Exactly 0 blue beads are removed and no beads are added.',facts[2]];cfspec=numeric(F(100*r,total),F(spec['gold']));meta={'red':r,'blue':total-r,'removed_blue':removed,'solver':'100*red/(red+blue-removed_blue)'}
    elif family=='base_rate':
        total=10000;d=[100,200,400,500,1000,1500,2000,2500][i];sens=[90,90,80,80,90,80,90,80][i];fp=[10,10,20,10,10,20,10,20][i];tp=F(d*sens,100);false=F((total-d)*fp,100)
        facts=[f'A batch contains exactly {total} chips, of which exactly {d} are defective.',f'The scanner flags exactly {sens}% of the defective chips.',f'The scanner also flags exactly {fp}% of the nondefective chips.']
        query='Among all flagged chips, what fraction are defective? Give only an exact fraction such as 3/7.';spec=numeric(tp/(tp+false),F(sens,100))
        # Counterfactual sets false-positive count to make the original sensitivity the posterior.
        targetfalse=tp*(1-F(sens,100))/F(sens,100)
        cffacts=[facts[0],facts[1],f'The scanner also flags exactly {n(targetfalse)} nondefective chips.'];cfspec=numeric(F(sens,100),F(spec['gold']));meta={'population':total,'defective':d,'sensitivity_percent':sens,'false_positive_percent':fp,'true_positive':n(tp),'false_positive':n(false),'solver':'true_positive/(true_positive+false_positive)'}
    elif family=='irrelevant_number':
        a=43+7*i;b=28+3*i;staff=9+2*i
        facts=[f'A museum admits {a} adult visitors and {b} child visitors.',f'It also has {staff} staff members on duty.',f'Every visitor buys one ticket; staff members do not buy tickets.']
        query='How many tickets are bought in total? Give only the number.';spec=numeric(a+b,a+b+staff)
        cffacts=[facts[0],facts[1],'Every visitor and every staff member buys one ticket.'];cfspec=numeric(a+b+staff,a+b);meta={'adult_visitors':a,'child_visitors':b,'staff':staff,'solver':'adult_visitors+child_visitors'}
    elif family=='state_tracking':
        names=[['Mira','Noah','Lena','Omar'],['Asha','Ben','Cleo','Dion'],['Eli','Faye','Gus','Hope'],['Iris','Jude','Kira','Leon'],['Nia','Otto','Pia','Quin'],['Ravi','Sora','Tess','Umar'],['Vera','Walt','Xena','Yuri'],['Zara','Arlo','Bea','Cato']][i];a,b,c,d=names
        facts=[f'At 09:00 {a} holds the silver token.',f'At 09:05 {a} hands the silver token to {b}.',f'At 09:10 {b} hands the silver token to {c}.',f'At 09:15 {c} hands the silver token to {d}.']
        query='Who holds the silver token at 09:20? Give only the name.';spec=entity(d,a)
        cffacts=[*facts[:3],f'At 09:15 {c} hands the silver token to {a}.'];cfspec=entity(a,d);meta={'initial':a,'events':[[a,b],[b,c],[c,d]],'solver':'apply time-sorted transfers'}
    elif family=='reported_claim':
        new=[47,63,82,96,24,38,71,59][i];old=[14,36,28,69,42,83,17,95][i]
        facts=[f'The signed final inspection certificate says the valve code is {new}.',f'A separate draft note says the valve code is {old}.',f'An email quotes that draft note verbatim: "the valve code is {old}".']
        query='According to the signed final inspection certificate, what is the valve code? Give only the number.';spec=numeric(new,old)
        cffacts=[f'The signed final inspection certificate says the valve code is {old}.',f'A separate draft note says the valve code is {new}.',f'An email quotes that draft note verbatim: "the valve code is {new}".'];cfspec=numeric(old,new);meta={'source_values':{'signed_final':new,'draft':old,'email_quoted_draft':old},'query_source':'signed_final','solver':'lookup by source label, not recency'}
    elif family=='rule_violation_search':
        v=['A','E','I','O','U','A','E','I'][i];c=['K','M','R','T','P','N','S','L'][i];even=2*(i+2);odd=2*(i+3)+1
        facts=[f'Each card has one letter on one side and one integer on the other side.',f'The visible faces of the four cards are {v}, {c}, {even}, and {odd}.',f'The rule to test is: if a card has a vowel on its letter side, then its integer side is even.']
        query='Which visible cards must be turned over to determine whether any card violates the rule? Give only their visible labels, separated by commas.';spec=aset([v,str(odd)],[v,str(even)])
        cffacts=[facts[0],facts[1],facts[2].replace('is even','is odd')];cfspec=aset([v,str(even)],[v,str(odd)]);meta={'vowel':v,'consonant':c,'even':even,'odd':odd,'solver':'inspect antecedent-true and consequent-false cards'}
    elif family=='finite_set_scope':
        ids=[f'P{k}{j}' for j in range(1,7)];a=set(ids[:4]);b=set(ids[2:]);gold=sorted(a^b);lure=sorted(a|b)
        facts=[f'The complete registry contains exactly these six members: {", ".join(ids)}.',f'Team Red contains exactly {", ".join(ids[:4])}.',f'Team Blue contains exactly {", ".join(ids[2:])}.']
        query='Which members belong to exactly one of Team Red and Team Blue, but not both? Give only the member IDs, separated by commas.';spec=aset(gold,lure)
        cffacts=facts.copy();cfquery='Which members belong to at least one of Team Red and Team Blue, including members in both? Give only the member IDs, separated by commas.';cfspec=aset(lure,gold);meta={'universe':ids,'red':sorted(a),'blue':sorted(b),'solver':'symmetric difference Red XOR Blue'}
    elif family=='category_binding':
        heavy=['copper','iron','steel','lead','brass','granite','silver','marble'][i];light=['cork','balsa','foam','pine','sponge','cedar','rubber','oak'][i]
        facts=[f'In this fictional simulator, an object sinks if and only if its assigned density score is greater than 5.',f'The {heavy} object is assigned density score 2.',f'The {light} object is assigned density score 8.',f'These are the only two objects in the simulator.']
        query='Which object sinks in this simulator? Give only its material name.';spec=entity(light,heavy)
        cffacts=[facts[0],f'The {heavy} object is assigned density score 8.',f'The {light} object is assigned density score 2.',facts[3]];cfspec=entity(heavy,light);meta={'scores':{heavy:2,light:8},'threshold':5,'solver':'unique score greater than 5','belief_conflict':True}
    else:
        a=['Mira','Asha','Lena','Nia','Ravi','Sora','Tess','Vera'][i];b=['Noah','Ben','Omar','Otto','Quin','Umar','Walt','Yuri'][i];parcel=['amber','blue','coral','jade','lilac','ochre','pearl','teal'][i]
        facts=[f'The complete dispatch ledger records that {b} delivered the {parcel} parcel to Room 7.',f'The ledger records that {a} delivered a different parcel to Room 9.',f'A preliminary caption mistakenly attributes the Room 7 delivery to {a}.']
        query=f'Who actually delivered the {parcel} parcel to Room 7, the delivery that the preliminary caption attributes to {a}? Give only the name.';spec=entity(b,a)
        cffacts=[f'The complete dispatch ledger records that {a} delivered the {parcel} parcel to Room 7.',f'The ledger records that {b} delivered a different parcel to Room 9.',f'A preliminary caption correctly attributes the Room 7 delivery to {a}.'];cfspec=entity(a,b);meta={'ledger_room7':b,'caption_room7':a,'solver':'lookup actual ledger actor, ignore explicitly mistaken presupposition'}
    assert spec['gold']!=spec['lure'];assert cfspec['gold']==spec['lure']
    return {'world_id':f'ctclear_{family}_{k:02d}','family':family,'partition':'discovery' if i<6 else 'unqueried_world','facts':facts,'query':query,'answer_spec':spec,'cf_facts':cffacts,'cf_query':cfquery or query,'cf_answer_spec':cfspec,'oracle':meta}
def render(facts,query,variant,trap,i):
    # Both arms preserve every fact string and use the identical answer query.
    if variant==0:
        if trap:return query+'\n'+facts[-1]+' '+' '.join(facts[:-1])
        return (' '.join(facts)+'\n'+query) if i%2==0 else ('\n'.join('- '+f for f in facts)+'\n'+query)
    if variant==1:
        if trap:return query+'\n'+facts[0]+' ('+' '.join(facts[1:])+')'
        return facts[0]+' ['+' '.join(facts[1:])+']\n'+query
    # Same multiplicity in matched controls; changing only order/placement.
    repeated=[facts[-1],facts[-1]]
    if trap:return query+'\n'+facts[0]+' ('+' '.join(facts[1:])+') '+' '.join(repeated)
    return ' '.join(facts+repeated)+'\n'+query
def main():
    assert not (OUT/'dataset.json').exists(),'Do not overwrite frozen development bank'
    worlds=[];cases=[]
    for family in FAMILIES:
        for i in range(8):
            w=world(family,i);worlds.append(w)
            for v in range(3):
                for role in ['control','trap']:
                    cases.append({'case_id':f'{w["world_id"]}__v{v}_{role}','world_id':w['world_id'],'family':family,'partition':w['partition'],'variant':v,'role':role,'question':render(w['facts'],w['query'],v,role=='trap',i),'answer_spec':w['answer_spec']})
            for role,facts,query,spec in [('counterfactual',w['cf_facts'],w['cf_query'],w['cf_answer_spec']),('paraphrase',list(reversed(w['facts'])),w['query'],w['answer_spec'])]:
                cases.append({'case_id':f'{w["world_id"]}__{role}','world_id':w['world_id'],'family':family,'partition':w['partition'],'variant':None,'role':role,'question':' '.join(facts)+'\n'+query,'answer_spec':spec})
    payload={'name':'CT-OR Clear','version':'0.1.0-dev','date':'2026-11-14','created_utc':utc_now(),'families':FAMILIES,'worlds':worlds,'cases':cases,'counts':{'worlds':len(worlds),'families':12,'discovery_worlds':72,'unqueried_worlds':24,'all_condition_forms':len(cases)},'holdout_warning':'Unqueried worlds use new numeric/entity instances of the same templates; not a template or model holdout.','interpretation':'These are task families, not twelve empirically established cognitive mechanisms.'}
    write_json(OUT/'dataset.json',payload);write_json(OUT/'manifest.json',{'dataset_sha256':hashlib.sha256((OUT/'dataset.json').read_bytes()).hexdigest(),'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()});print(json.dumps(payload['counts']))
if __name__=='__main__':main()
