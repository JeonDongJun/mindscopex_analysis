"""Submit only still-unsent original jobs, one scoped stage per independent case."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import resume_ct_or_clear_multivendor_20261115 as recovery
from scripts import run_ct_or_clear_multivendor_20261115 as R
def main():
    p=argparse.ArgumentParser();p.add_argument('--source-stage',required=True);p.add_argument('--prefix',required=True);a=p.parse_args();R.bind()
    source=R.read(R.OUT/('stage_'+a.source_stage)/'jobs.json')
    seen={(r['model'],r['case_id'],r.get('replicate',0))for r in R.E.rows()}
    missing=[j for j in source['jobs']if(j['model'],j['case']['case_id'],j.get('replicate',0))not in seen]
    print(json.dumps({'unsent':len(missing),'source_stage':a.source_stage}),flush=True)
    for i,j in enumerate(missing):
        stage=a.prefix+f'_{i:03d}';R.E.freeze(stage,[{'model':j['model'],'case':j['case'],'replicate':j.get('replicate',0),'source_original_job_id':j['job_id']}],
            {'source_jobs_sha256':R.sha(R.OUT/('stage_'+a.source_stage)/'jobs.json'),'one_unsubmitted_independent_question':True,'no_filtered_prompt_retries':True})
        recovery.run(stage)
if __name__=='__main__':main()
