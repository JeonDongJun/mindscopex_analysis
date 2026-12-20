"""Prepare an exact metadata-only stage proposal; never executes model calls."""
from pathlib import Path
import argparse,hashlib,json
R=Path(__file__).resolve().parents[1];O=R/'results/ct_or_clear_9b_aligned_sae_20261119';B=R/'_workspace/ct_or_clear_9b_aligned_sae_20261119/bundle'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def prepare(stage):
    p=read(B/'baseline_plan.json');start=read(R/'_workspace/ct_or_clear_9b_aligned_sae_20261119/runtime_start.json')
    run=O/'verified_remote/run';ledger=read(run/'ledger.json') if (run/'ledger.json').exists() else {'generations':0,'TF_forwards':0}
    datafile={'qa':'discovery_dataset.json','discovery':'discovery_dataset.json','raw':'discovery_dataset.json','fit_train':'discovery_dataset.json',
              'calibration':'calibration_dataset.json','final':'locked_final_dataset.json'}[stage]
    job={'stage':stage,'dataset_file':datafile,'dataset_sha256':p['panel_sha256'][datafile],
        'plan_sha256':sha(B/'baseline_plan.json'),'root_protocol_sha256':p['root_protocol_sha256'],
        'source_manifest_sha256':p['source_manifest_sha256'],'code_sha256':sha(B/'worker.py'),
        'original_allocation_start_unix':start['unix'],'expected_ledger':ledger,
        'native_BF16_OFF':True,'primary_output_cap':64,'secondary_extensions':False}
    if stage=='qa':
        assert ledger=={'generations':0,'TF_forwards':0}
        job.update(maximum_new_generations=8,maximum_new_TF_forwards=4,
            expected_ledger_after={'generations':8,'TF_forwards':4},QA_labels=['native_control','native_trap','zero_workforce','zero_first_content',
                'self_T_prompt','L31_readout_C_copy','L31_workforce_C_negative','bounded_nonzero_unit'])
    elif stage=='discovery':job.update(maximum_new_generations=192,maximum_new_TF_forwards=0)
    elif stage in ('raw','fit_train'):
        job['discovery_baseline_sha256']=sha(run/'discovery/baseline.jsonl')
        s=read(run/'discovery/selection.json')
        if stage=='raw':job.update(maximum_new_generations=len(s['seed_worlds'])*96,maximum_new_TF_forwards=0)
        else:
            sites=read(run/'localization/selected_sites.json')['sites']
            job.update(selected_sites_sha256=sha(run/'localization/selected_sites.json'),
                maximum_new_generations=len(sites)*2*(7*len(s['seed_worlds'])+2*4*len(s['train_worlds'])),
                maximum_new_TF_forwards=len(sites)*len(s['seed_worlds'])*2*(2*16+1))
    elif stage=='calibration':
        f=run/'fit_train/train_freeze.json';freeze=read(f)
        job.update(train_freeze_file='run/fit_train/train_freeze.json',train_freeze_sha256=sha(f),
            maximum_new_generations=96*(1+len(freeze['shortlist'])),maximum_new_TF_forwards=0)
    else:
        f=run/'calibration/final_freeze.json';freeze=read(f)
        job.update(final_freeze_file='run/calibration/final_freeze.json',final_freeze_sha256=sha(f),
            maximum_new_generations=96*(1+7*len(freeze['policies'])),maximum_new_TF_forwards=0)
    path=O/f'proposed_{stage}_job.json';payload=json.dumps(job,indent=2)+'\n'
    assert not path.exists() or path.read_text(encoding='utf8')==payload,'Never silently revise an existing proposal'
    path.write_text(payload,encoding='utf8');print(json.dumps({'stage':stage,'job_sha256':sha(path),'plan_sha256':job['plan_sha256'],'maximum_new_generations':job['maximum_new_generations']}))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=('qa','discovery','raw','fit_train','calibration','final'));prepare(a.parse_args().stage)
