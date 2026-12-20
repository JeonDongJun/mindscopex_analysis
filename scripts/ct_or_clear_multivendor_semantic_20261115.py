"""Uniform answer-format and percentage sensitivity audit; primary grades stay frozen."""
from __future__ import annotations
import argparse,collections,hashlib,json,re,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import run_ct_or_clear_multivendor_20261115 as R
from scripts import audit_ct_or_clear_rounding_20261114 as A
from scripts.openrouter_common import read_jsonl,utc_now
DATA=R.DATA;OUT=R.OUT
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def clean_scalar(s):
    s=s.strip().strip('`* _').strip()
    if s.startswith('$') and s.endswith('$'):s=s[1:-1].strip()
    if s.startswith(r'\(') and s.endswith(r'\)'):s=s[2:-2].strip()
    if s.startswith(r'\[') and s.endswith(r'\]'):s=s[2:-2].strip()
    frac=re.fullmatch(r'\\(?:d?frac)\s*\{([+-]?\d+)\}\s*\{([+-]?\d+)\}',s)
    if frac:return frac[1]+'/'+frac[2]
    return s
def terminal_box(text):
    s=text.strip().removesuffix('.').strip().removesuffix('$').strip()
    if s.endswith(r'\)'):s=s[:-2].rstrip()
    start=s.rfind(r'\boxed{')
    if start<0:return None
    pos=start+len(r'\boxed{');depth=1;end=pos
    while end<len(s) and depth:
        if s[end]=='{':depth+=1
        elif s[end]=='}':depth-=1
        end+=1
    if depth or s[end:].strip():return None
    return clean_scalar(s[pos:end-1])
def semantic(case,row):
    primary=row['grade']['outcome'];result={'exact_outcome':primary,'semantic_outcome':primary,'format_rule':'original_parser'}
    if row.get('status')!='ok' or row.get('finish_reason')=='length':return result
    if not row.get('response','').strip():return dict(result,semantic_outcome='missing_output',format_rule='empty_response')
    kind=case['answer_spec']['kind'];text=row['response'];final,rule=R.V.extract_final(text,kind)
    parsed=final
    if not parsed:
        # Only a terminal explicit field. Quoted/intermediate numbers are never scanned.
        marks=list(re.finditer(r'(?i)\bFINAL(?:\s+ANSWER)?\s*(?:\*\*)?\s*:\s*',text))
        if marks:
            candidate=clean_scalar(text[marks[-1].end():])
            if R.E.normalized(candidate,kind) is not None and (kind!='entity' or len(candidate.split())<=3):parsed=candidate;rule='terminal_inline_FINAL'
    if not parsed:
        candidate=terminal_box(text)
        if candidate is not None and R.E.normalized(candidate,kind) is not None:parsed=candidate;rule='terminal_boxed_answer'
    if not parsed:return dict(result,format_rule='unresolved')
    parsed=clean_scalar(parsed)
    g=R.E.grade_original(case['answer_spec'],parsed,row.get('finish_reason'))
    rr=dict(row,response=parsed,grade=g)
    rounded=A.audit(case,rr)
    return dict(result,semantic_outcome=rounded['semantic_outcome'],format_rule=rule,extracted_final=parsed,rounding_rule=rounded['audit_rule'])
def freeze():
    target=OUT/'semantic_audit_protocol.json'
    if target.exists():assert read(target)['source_sha256']==sha(Path(__file__));return
    R.V.write_json(target,{'utc':utc_now(),'source_sha256':sha(Path(__file__)),'initial_run_in_progress':True,
        'reason':'Inline FINAL and terminal boxed answers encountered; empty responses must not be treated as wrong answers.',
        'rules':['Original FINAL/whole/lastline parser first.','If unresolved, only the last word-boundary FINAL field with a standalone scalar/entity/set suffix ending the response.','Otherwise one terminal balanced boxed scalar/label/set, allowing simple LaTex fraction.','No arbitrary intermediate numeric search, no LLM judge.','Percentage questions alone use the previous half-ULP rule uniformly; exactfractionquestions retain exactness.','Empty visible output is missing_output.','Original grades and initial selection remain unchanged; semantic additions are an explicitly separate evidence tier.'],
        'model_scope':'All eight new models and three historical model references under identical audit.'})
def audit():
    freeze();cases={c['case_id']:c for c in read(DATA)['cases']};rows=[r for p in OUT.glob('stage_*/responses.jsonl') for r in read_jsonl(p)]
    aa=[dict(job_id=r['job_id'],model=r['model'],world_id=r['world_id'],family=r['family'],role=r['role'],variant=r['variant'],replicate=r.get('replicate',0),**semantic(cases[r['case_id']],r))for r in rows]
    lookup={(a['model'],a['world_id'],a['variant'],a['replicate'],a['role']):a for a in aa};pairs=[]
    for (m,w,v,rep,role),t in lookup.items():
        if role!='trap':continue
        c=lookup.get((m,w,v,rep,'control'))
        if not c:continue
        strict=c['exact_outcome']=='correct' and t['exact_outcome']=='lure';sem=c['semantic_outcome']=='correct' and t['semantic_outcome']=='lure'
        pairs.append({'model':m,'world_id':w,'family':t['family'],'variant':v,'replicate':rep,'strict_TSP':strict,'semantic_TSP':sem,'semantic_added_TSP':sem and not strict})
    out={'protocol_sha256':sha(OUT/'semantic_audit_protocol.json'),'rows':len(rows),'changed_outcomes':sum(a['exact_outcome']!=a['semantic_outcome'] for a in aa),
        'changes':dict(collections.Counter(a['exact_outcome']+'->'+a['semantic_outcome'] for a in aa if a['exact_outcome']!=a['semantic_outcome'])),
        'models':[{'model':m,'semantic_outcomes':dict(collections.Counter(a['semantic_outcome'] for a in aa if a['model']==m)),
            'strict_TSP_worlds':len({p['world_id']for p in pairs if p['model']==m and p['replicate']==0 and p['strict_TSP']}),
            'semantic_TSP_worlds':len({p['world_id']for p in pairs if p['model']==m and p['replicate']==0 and p['semantic_TSP']})}for m in R.MODELS]}
    (OUT/'report').mkdir(exist_ok=True);R.V.write_json(OUT/'report/semantic_audit.json',{'summary':out,'audits':aa,'paired':pairs});print(json.dumps(out,ensure_ascii=False))
def missing_recheck():
    rows=[r for p in OUT.glob('stage_*/responses.jsonl') for r in read_jsonl(p)]
    cases={c['case_id']:c for c in read(DATA)['cases']};jobs=[]
    for r in rows:
        if r['role']in['control','trap'] and r.get('replicate',0)==0 and r.get('status')=='ok' and not r.get('response','').strip():
            jobs.append({'model':r['model'],'case':cases[r['case_id']],'replicate':3,'original_empty_job_id':r['job_id']})
    R.E.freeze('missing_recheck',jobs,{'one_fresh_same_prompt_after_empty_output':True,'not_replacing_initial_missing_output':True})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['freeze','audit','missing_recheck']);a=p.parse_args();R.bind()
    {'freeze':freeze,'audit':audit,'missing_recheck':missing_recheck}[a.action]()
