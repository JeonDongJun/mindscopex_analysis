"""Confirm semantic-only observations without replacing the primary evidence tier."""
from __future__ import annotations
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import run_ct_or_clear_multivendor_20261115 as R
from scripts import ct_or_clear_multivendor_semantic_20261115 as S
from scripts.openrouter_common import read_jsonl,utc_now
def main():
    R.bind();S.audit();audit=R.read(R.OUT/'report/semantic_audit.json');primary={(m,w)for m,w,v in R.E.tsp_hits()};chosen={}
    for p in sorted(audit['paired'],key=lambda p:(p['model'],p['world_id'],p['variant'])):
        key=(p['model'],p['world_id'])
        if p['replicate']==0 and p['semantic_TSP']and key not in primary:chosen.setdefault(key,p['variant'])
    data=R.read(R.DATA);cases={(c['world_id'],c['variant'],c['role']):c for c in data['cases']}
    existing={(j['model'],j['case']['case_id'])for p in R.OUT.glob('stage_*/jobs.json')for j in R.read(p)['jobs']}
    selection=[{'model':m,'world_id':w,'variant':v,'evidence_tier':'semantic_only'}for(m,w),v in chosen.items()]
    R.V.write_json(R.OUT/'semantic_confirmation_selection.json',{'utc':utc_now(),'audit_protocol_sha256':R.sha(R.OUT/'semantic_audit_protocol.json'),'selected':selection,'primary_selection_not_changed':True})
    jobs=[]
    for(m,w),v in chosen.items():
        for rep in [1,2]:
            for role in ['control','trap']:jobs.append({'model':m,'case':cases[(w,v,role)],'replicate':rep,'evidence_tier':'semantic_only'})
        for role in ['counterfactual','paraphrase']:
            case=cases[(w,None,role)]
            if(m,case['case_id'])not in existing:jobs.append({'model':m,'case':case,'evidence_tier':'semantic_only'})
    R.E.freeze('semantic_confirmation',jobs,{'selection_sha256':R.sha(R.OUT/'semantic_confirmation_selection.json'),'strict_primary_selection_unchanged':True})
    print(json.dumps({'semantic_only_model_worlds':len(chosen),'jobs':len(jobs)}))
if __name__=='__main__':main()
