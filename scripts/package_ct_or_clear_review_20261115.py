import hashlib
import json
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/ct_or_clear_review_20261115'
files=[
    'docs/ct_or_clear_bilingual_review_20261115.md',
    'docs/ct_or_clear_generalization_plan_20261115.md',
    'results/ct_or_clear_review_20261115/samples_bilingual.json',
    'results/ct_or_clear_review_20261115/acronym_evidence.json',
    'results/ct_or_clear_review_20261115/review_audit.json',
    'results/ct_or_clear_review_20261115/root_bilingual_audit.json',
    'experiments/assets/ct_or_clear_v02_20261114/dataset.json',
    'experiments/assets/ct_or_clear_v02_20261114/manifest.json',
    'scripts/build_ct_or_clear_bilingual_review_20261115.py',
    'scripts/audit_ct_or_clear_bilingual_20261115.py',
    'scripts/package_ct_or_clear_review_20261115.py',
]
manifest={name:{'bytes':(ROOT/name).stat().st_size,'sha256':hashlib.sha256((ROOT/name).read_bytes()).hexdigest()} for name in files}
target=OUT/'CT_OR_Clear_v02_bilingual_review_20261115.zip'
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
    for name in files:
        z.write(ROOT/name,name)
    z.writestr('review_manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2))
with zipfile.ZipFile(target) as z:
    assert z.testzip() is None
    for name,meta in manifest.items():
        assert hashlib.sha256(z.read(name)).hexdigest()==meta['sha256']
receipt={'path':str(target.relative_to(ROOT)).replace('\\','/'),'bytes':target.stat().st_size,
         'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'files':len(files),'CRC_and_file_hashes':'PASS'}
(OUT/'delivery_manifest.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(receipt))
