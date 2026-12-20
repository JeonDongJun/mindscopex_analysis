"""Use separately audited adaptive banks without altering archived R1 or runner."""
from __future__ import annotations
import argparse,collections,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import run_ct_or_clear_adaptive_20261115 as R

def run_round(revision,candidate_path):
    assert revision in [2,3]
    path=Path(candidate_path).resolve()
    assert path.is_relative_to(R.ROOT)
    bank=R.read(path);assert bank['source_dataset_sha256']==R.SOURCE_SHA
    assert all(c['revision']==revision for c in bank['candidates'])
    assert len(bank['candidates'])==720
    targets=R.read(R.OUT/'target_selection.json')
    assert not any(m=='z-ai/glm-5.2' for ms in targets['targets'].values() for m in ms)
    receipt=R.OUT/f'standalone_round{revision}_entrypoint.json'
    expected={'revision':revision,'entrypoint_sha256':R.sha(Path(__file__)),'candidate_path':R.rel(path),'candidate_sha256':R.sha(path),'stable_target_selection_sha256':R.sha(R.OUT/'target_selection.json'),'base_plan_sha256':R.sha(R.OUT/'run_plan.json')}
    if not receipt.exists():R.write_json(receipt,dict(expected,utc=R.utc_now(),scope='Adaptive next wording based on prior round; original R1 bank and main execution code unchanged. Only exact source facts/query/gold/lure, preaudited candidate snapshot frozen before calls.'))
    saved=R.read(receipt)
    assert all(saved[k]==v for k,v in expected.items())
    R.CAND=path
    R.run_round(revision)

def finalize():
    R.assert_frozen();R.confirm();R.export()
    candidates=R.frozen_candidates()
    full={'name':'CT-OR Clear Adaptive full development bank','version':'0.4.0-dev','source_dataset_sha256':R.SOURCE_SHA,'source_worlds':720,'candidate_revisions':3,'candidate_count':len(candidates),'candidates':list(candidates.values()),'frozen_round_hashes':{R.rel(p):R.sha(p) for p in sorted((R.OUT/'candidate_rounds').glob('revision*.json'))},'warning':'Contains all candidate wordings, including failures and unqueried edits for early-stopped worlds. Not the frontier-observed-only subset. All source worlds exposed development.'}
    R.write_json(R.OUT/'full_adaptive_development_bank.json',full)
    R.emit({'full_adaptive_candidate_count':len(candidates),'source_worlds':720,'qualified_main':R.read(R.OUT/'summary.json')['new_qualified_worlds'],'rescue_separate':(R.OUT/'control_rescue/summary.json').exists()})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['round','finalize']);p.add_argument('--revision',type=int);p.add_argument('--candidates');a=p.parse_args()
    if a.action=='round':run_round(a.revision,a.candidates)
    else:finalize()
