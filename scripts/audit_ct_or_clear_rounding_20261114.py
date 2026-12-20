"""Uniform semantic rounding audit; never changes frozen exact selection grades."""
from __future__ import annotations
import collections,hashlib,json,re,sys
from fractions import Fraction as F
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.openrouter_common import read_jsonl,utc_now
from scripts.run_ct_or_clear_v02_20261114 import write_json,extract_final
DATA=ROOT/'experiments/assets/ct_or_clear_v02_20261114/dataset.json';OUT=ROOT/'results/ct_or_clear_v02_20261114'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def audit(case,row):
    prior=row['grade']['outcome'];result={'exact_outcome':prior,'semantic_outcome':prior,'audit_rule':'not_applicable'}
    if row['status']!='ok' or row.get('finish_reason')=='length':return result
    spec=case['answer_spec'];query=case['question'].casefold()
    if spec['kind']!='number' or 'percentage' not in query or 'exact fraction' in query:return result
    final,method=extract_final(row.get('response',''),'number');s=final.strip().strip('`* _\"\'$').removesuffix('%').strip().removesuffix('.').replace(',','')
    if not re.fullmatch(r'[+-]?\d+(?:\.\d+)?',s):return dict(result,audit_rule='percentage_not_plain_scalar')
    value=F(s);places=len(s.rsplit('.',1)[1]) if '.' in s else 0;half=F(1,2*10**places);gold=F(spec['gold']);lure=F(spec['lure']);g=abs(value-gold)<=half;l=abs(value-lure)<=half
    if g and l:outcome='manual_review'
    elif g:outcome='correct'
    elif l:outcome='lure'
    else:outcome=prior
    return dict(result,semantic_outcome=outcome,audit_rule='percentage_nearest_reported_decimal_half_ULP',reported_places=places,half_ULP=str(half),value=str(value),gold_match=g,lure_match=l,final_extraction=method)
def main():
    report=OUT/'report';report.mkdir(parents=True,exist_ok=True);protocol=report/'rounding_audit_protocol.json'
    rules={'recorded_utc':utc_now(),'source_sha256':sha(Path(__file__)),'scope':'UniformpercentagequestionsC/T/CF/P;plainfinalscalaronly;notexplicitexactfractionquestions.','tolerance':'Withinhalfunitoflastreporteddecimalplace,inclusive. Integersareprecision0. Ifbothgoldandlurematch,manual_review. Neverextractarbitraryintermediatenumbers.','selection':'Originalstrictgradesfrozenandusedforalladaptivechoices. Thisauditdoesnotchangejobs,prompts,rawgradesororiginalTSPselection. Extraobservationsreportedasseparaterounding_audit_tier.','disclosure':'Ruleaddedafterinitialpercentageanswerroundingwasobserved;reportedasposthocmeasurementcorrectionandsensitivityanalysis.'}
    if not protocol.exists():write_json(protocol,rules)
    else:assert read(protocol)['source_sha256']==sha(Path(__file__))
    data=read(DATA);cases={c['case_id']:c for c in data['cases']};rows=[r for p in OUT.glob('stage_*/responses.jsonl') for r in read_jsonl(p)];audits=[];by={}
    for r in rows:
        a=dict(job_id=r['job_id'],model=r['model'],world_id=r['world_id'],family=r['family'],role=r['role'],variant=r['variant'],replicate=r.get('replicate',0),response=r.get('response'),**audit(cases[r['case_id']],r));audits.append(a);by[(r['model'],r['world_id'],r['variant'],r.get('replicate',0),r['role'])]=a
    pairs=[]
    for key,t in by.items():
        m,w,v,rep,role=key
        if role!='trap':continue
        c=by.get((m,w,v,rep,'control'))
        if not c:continue
        strict=c['exact_outcome']=='correct' and t['exact_outcome']=='lure';semantic=c['semantic_outcome']=='correct' and t['semantic_outcome']=='lure'
        pairs.append({'model':m,'world_id':w,'family':t['family'],'variant':v,'replicate':rep,'exact_TSP':strict,'semantic_TSP':semantic,'rounding_added_TSP':semantic and not strict,'control_job_id':c['job_id'],'trap_job_id':t['job_id']})
    summary={'protocol_sha256':sha(protocol),'rows':len(rows),'changed_outcomes':sum(a['exact_outcome']!=a['semantic_outcome'] for a in audits),'changes':dict(collections.Counter(a['exact_outcome']+'->'+a['semantic_outcome'] for a in audits if a['exact_outcome']!=a['semantic_outcome'])),'additional_discovery_TSP_worlds':sorted({p['world_id'] for p in pairs if p['replicate']==0 and p['rounding_added_TSP']}),'models':[]}
    for m in read(OUT/'run_plan.json')['models']:
        aa=[a for a in audits if a['model']==m];pp=[p for p in pairs if p['model']==m and p['replicate']==0];summary['models'].append({'model':m,'exact_outcomes':dict(collections.Counter(a['exact_outcome'] for a in aa)),'semantic_outcomes':dict(collections.Counter(a['semantic_outcome'] for a in aa)),'strict_TSP_worlds':len({p['world_id'] for p in pp if p['exact_TSP']}),'semantic_TSP_worlds':len({p['world_id'] for p in pp if p['semantic_TSP']}),'added_rounding_TSP_worlds':len({p['world_id'] for p in pp if p['rounding_added_TSP']})})
    write_json(report/'rounding_audit.json',{'summary':summary,'audits':audits,'paired':pairs});print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()
