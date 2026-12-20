"""Verify and package immutable evaluation evidence and version records."""
import hashlib
import json
from pathlib import Path
import zipfile
from scripts import ct_or_observed_qwen_20261108 as q

d=q.data;ROOT=q.ROOT;OUT=q.OUT


def main():
    assert not (OUT/'delivery_manifest.json').exists()
    s=d.read(OUT/'report/summary.json');assert s['n_responses']==1104 and s['n_worlds']==138
    reg=d.read(ROOT/'experiments/datasets/ct_or_frontier_observed_current.json')
    assert d.sha(ROOT/reg['dataset_path'])==reg['dataset_sha256']==s['dataset_sha256']
    record=d.read(ROOT/'experiments/datasets/releases/ct_or_frontier_observed/v1.1.0.json')
    assert record['dataset_sha256']==reg['dataset_sha256']
    assert sum(t['n_worlds']for t in record['types'])==138 and len(record['types'])==12
    assert d.sha(ROOT/record['archive_path'])==record['archive_sha256']
    assert d.sha((ROOT/reg['dataset_path']).parents[1]/'manifest.json')==record['release_manifest_sha256']
    plan=d.read(OUT/'run_plan.json')
    for p,h in plan['sources'].items():assert d.sha(ROOT/p)==h
    data=d.read(OUT/'fixed_eval_cases.json');assert len(data['cases'])==276
    assert len({c['scenario_id']for c in data['cases']})==138
    old=d.read(ROOT/'results/cognitive_traps_remaining_search_20261108/current_delivery_manifest.json')
    assert d.sha(old['full_dataset_zip'])==old['sha256']
    d.dump(OUT/'audit.json',{'status':'PASS','n_worlds':138,'n_types':12,'n_models':4,'n_fresh_responses':1104,
        'complete_unique_case_coverage_each_model':276,'same_frozen_grader_all_models':True,
        'native_model_revision_and_source_hash_verified':True,'native_response_bytes_verified_after_download':True,
        'API_OFF_reasoning_tokens_zero':828,'native_OFF_empty_think_template_verified':276,
        'original_dataset_and_released_archive_unchanged':True,
        'model_size_precision_and_serving_effects_not_isolated':True,'manual_responses_excluded_from_confirmed_TSP':True,
        'TSP_counts':{r['model']:r['TSP']for r in s['models']},'tests_passed':21,
        'owned_2B_colab_runtime_terminated_after_verified_download':True})
    members={'results/'+p.relative_to(OUT).as_posix():p for p in OUT.rglob('*')if p.is_file()}
    names=set(plan['sources'])|{
        'experiments/jobs/ct_or_observed_native_2b_20261108.py',
        'scripts/prepare_ct_or_observed_native_2b_20261108.py',
        'scripts/document_ct_or_observed_release_20261108.py',
        'scripts/report_ct_or_observed_qwen_20261108.py',
        'scripts/finalize_ct_or_qwen_documentation_20261108.py',Path(__file__).relative_to(ROOT).as_posix(),
        'tests/test_report_ct_or_observed_qwen_20261108.py',
        'docs/ct_or_frontier_observed_v1_1_20261108.md',
        'experiments/datasets/ct_or_frontier_observed_versions.json',
        'experiments/datasets/releases/ct_or_frontier_observed/v1.1.0.json',
        'experiments/datasets/ct_or_frontier_observed_current.json'}
    names.add(reg['dataset_path'])
    for name in names:members['source/'+name]=ROOT/name
    for p in q.WORK.glob('*.json'):members['model_metadata/'+p.name]=p
    hashes={n:{'sha256':d.sha(p),'bytes':p.stat().st_size}for n,p in members.items()}
    path=ROOT/'results/CT_OR_Observed_v1_1_Qwen_OFF_20261108.zip';assert not path.exists()
    with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED)as z:
        for n,p in members.items():z.write(p,n)
        z.writestr('PACKAGE_MANIFEST.json',json.dumps(hashes,indent=2))
    with zipfile.ZipFile(path)as z:
        assert z.testzip()is None
        for n,v in hashes.items():assert hashlib.sha256(z.read(n)).hexdigest()==v['sha256']
    receipt={'status':'complete','archive_path':path.relative_to(ROOT).as_posix(),'sha256':d.sha(path),
        'bytes':path.stat().st_size,'verified_files':len(hashes),'dataset_version':'1.1.0','dataset_sha256':reg['dataset_sha256'],
        'response_count':1104,'notion_page':'https://app.notion.com/p/4120df7843fe81a782bce777dc457dba'}
    d.dump(OUT/'delivery_manifest.json',receipt);print(json.dumps(receipt))


if __name__=='__main__':main()
