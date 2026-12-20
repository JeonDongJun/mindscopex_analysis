"""Root source/number/answer binding checks for reference Korean annotations."""
import collections
import hashlib
import json
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'results/ct_or_clear_review_20261115'
bankpath=ROOT/'experiments/assets/ct_or_clear_v02_20261114/dataset.json'
raw=bankpath.read_bytes()
bank=json.loads(raw)
samples=json.loads((BASE/'samples_bilingual.json').read_text(encoding='utf-8'))
assert samples['source_sha256']==hashlib.sha256(raw).hexdigest()
cases={c['case_id']:c for c in bank['cases']}
audit=[]
def numbers(s):
    # Remove grouping commas only, not list separators. IDs retain their digits.
    s=re.sub(r'(?<=\d),(?=\d{3}(?:\D|$))','',s)
    return collections.Counter(re.findall(r'\d+(?:/\d+)?',s))
for sample in samples['samples']:
    c=cases[sample['case_id']]
    assert c['partition']=='discovery'
    assert c['question']==sample['english_question']
    assert c['answer_spec']['gold']==sample['gold'] and c['answer_spec']['lure']==sample['lure']
    assert hashlib.sha256(sample['english_question'].encode()).hexdigest()==sample['english_question_sha256']
    en=sample['english_question'];ko=sample['korean_reference_translation']
    assert numbers(en)==numbers(ko),(sample['case_id'],numbers(en),numbers(ko))
    assert en.count('(')==ko.count('(') and en.count(')')==ko.count(')')
    if c['answer_spec']['kind']=='entity':
        for name in [sample['gold'],sample['lure']]:
            assert en.count(name)==ko.count(name),(sample['case_id'],name)
    if sample['family']=='category_binding':
        assert '조류로' in ko and '포유류로' in ko
    audit.append({'case_id':c['case_id'],'verbatim_English':True,'gold_lure_bound':True,
                  'numeric_multiset_and_parentheses_preserved':True,'reference_translation_only':True})
assert len(audit)==len({r['family'] for r in samples['samples']})==12
out={'status':'PASS','date':'2026-11-15','n_samples':len(audit),'source_dataset_sha256':hashlib.sha256(raw).hexdigest(),
     'checks':audit,'reviewer':'root AI agent, not independent human annotation',
     'limits':['Number/name checks do not prove translation equivalence or equal trap effect.',
               'Root read all twelve reference translations; no independent human or Korean model experiment was performed.']}
(BASE/'root_bilingual_audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in out.items() if k!='checks'},ensure_ascii=False,indent=2))
