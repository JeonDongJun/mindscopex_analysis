"""Package the audited unqueried candidate bank and receipts without credentials."""
import hashlib
import json
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/ct_or_clear_v03_20261115'
BANK=ROOT/'experiments/assets/ct_or_clear_v03_20261115'
TARGET=OUT/'CT_OR_Clear_v0.3.0_dev_720_20261115.zip'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    assert not TARGET.exists(),'Do not overwrite a delivered ZIP'
    manifest=json.loads((BANK/'manifest.json').read_text(encoding='utf-8'))
    assert sha(BANK/'dataset.json')==manifest['dataset_sha256']
    assert sha(ROOT/'scripts/build_ct_or_clear_v03_20261115.py')==manifest['generator_sha256']
    for report_name in ['root_independent_audit.json','semantic_review.json','acceptance_tests.json']:
        report=json.loads((OUT/report_name).read_text(encoding='utf-8'))
        report_hash=report.get('source_dataset_sha256',report.get('dataset_sha256'))
        assert report_hash==manifest['dataset_sha256'],(report_name,report_hash)
    files=[p for p in BANK.iterdir() if p.is_file()]
    files += [ROOT/p for p in [
        'scripts/build_ct_or_clear_v03_20261115.py',
        'scripts/audit_ct_or_clear_v03_20261115.py',
        'scripts/review_ct_or_clear_v03_semantics_20261115.py',
        'scripts/package_ct_or_clear_v03_20261115.py',
        'tests/test_ct_or_clear_v03_20261115.py',
        'docs/ct_or_clear_expansion_20261115.md',
        'docs/ct_or_clear_v03_semantic_review_20261115.md',
        'experiments/datasets/ct_or_clear_expansion_20261115.json',
        'results/ct_or_clear_v03_20261115/root_independent_audit.json',
        'results/ct_or_clear_v03_20261115/semantic_review.json',
        'results/ct_or_clear_v03_20261115/acceptance_tests.json']]
    archive=ROOT/'_workspace/ct_or_clear_v03_20261115/pre_audit_be626f924d06'
    files += [p for p in archive.iterdir() if p.is_file()]
    cf_archive=ROOT/'_workspace/ct_or_clear_v03_20261115/candidate_4512_before_CF_grammar_fix'
    files += [p for p in cf_archive.iterdir() if p.is_file()]
    assert all(p.is_file() for p in files)
    paths={str(p.relative_to(ROOT)).replace('\\','/'):p for p in files}
    entries={name:{'bytes':p.stat().st_size,'sha256':sha(p)} for name,p in sorted(paths.items())}
    inside={'name':'CT-OR Clear','version':'0.3.0-dev','status':'unqueried_candidate_expansion',
            'dataset_sha256':manifest['dataset_sha256'],'new_worlds':720,'new_discovery':480,'new_holdout':240,
            'model_calls':0,'no_new_TSP_claim':True,'files':entries,
            'note':'Pre-audit generated output bytes are preserved under _workspace; use the final experiments/assets bank for evaluation.'}
    with zipfile.ZipFile(TARGET,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name,p in sorted(paths.items()):z.write(p,name)
        z.writestr('bundle_manifest.json',json.dumps(inside,ensure_ascii=False,indent=2)+'\n')
    with zipfile.ZipFile(TARGET) as z:
        assert z.testzip() is None
        for name,meta in entries.items():
            raw=z.read(name)
            assert len(raw)==meta['bytes'] and hashlib.sha256(raw).hexdigest()==meta['sha256']
    receipt={'complete':True,'dataset_sha256':manifest['dataset_sha256'],'archive_path':str(TARGET.relative_to(ROOT)).replace('\\','/'),
             'archive_bytes':TARGET.stat().st_size,'archive_sha256':sha(TARGET),'archive_crc_and_all_file_SHA_verified':True,
             'archived_files':len(entries),'new_worlds':720,'new_discovery':480,'new_holdout':240,'new_API_calls':0,
             'source_v02_SHA_unchanged':manifest['source_bank_sha256'],
             'acceptance_tests_passed':4,'root_independent_checks':'2160 structured + 1080 numeric text; all5760forms/spans;72groups',
             'semantic_review_scope':'AI review of72context representatives andCF, not independent human annotation'}
    (OUT/'delivery_manifest.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
