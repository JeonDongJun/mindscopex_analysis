"""Freeze a CF-aware scorer before the first native generation.

The inherited supplement assumes all logical gold answers are undetermined.
Counterfactual gold is necessarily true; map that supplement by logical status.
Original sources and the original plan remain intact.
"""
from pathlib import Path
import zipfile
from scripts import ct_or_observed_dataset_20261108 as d
from scripts.prepare_ct_or_observed_causal_20261108 import OUT,ROOT


def main():
    original=ROOT/'experiments/jobs/ct_or_observed_causal_20261108.py'
    target=ROOT/'experiments/jobs/ct_or_observed_causal_CF_v2_20261108.py'
    assert not target.exists()
    source=original.read_text(encoding='utf-8')
    helper='''
def map_counterfactual_grade(case,grade):
    if (case.get('role')=='counterfactual'
        and case['answer_spec']['gold']['type']=='logical_status'
        and case['answer_spec']['gold']['value']=='necessarily_true'
        and 'frozen_semantic_review'in grade):
        assert case['answer_spec']['lure']['value']=='undetermined'
        before=grade['outcome']
        mapped={'correct':'lure','lure':'correct'}.get(before,before)
        grade=copy.deepcopy(grade)
        grade['before_counterfactual_status_mapping']=before
        grade['outcome']=mapped
        grade['counterfactual_status_mapping']='The inherited logical supplement maps undetermined to correct and necessary_true to lure for original tasks; CF gold/lure are reversed.'
    return grade

'''
    marker='def run_model(key,plan,allcases,cohorts):'
    assert source.count(marker)==1;source=source.replace(marker,helper+marker)
    old="            grade=grader.grade(cases[cid],text,'length'if truncated else'stop',ev)"
    assert source.count(old)==1
    source=source.replace(old,old+"\n            grade=map_counterfactual_grade(cases[cid],grade)")
    source=source.replace("ROOT/'plan.json'","ROOT/'plan_v2.json'")
    target.write_text(source,encoding='utf-8')
    plan=d.read(OUT/'plan.json');plan.update(worker_sha256=d.sha(target),
        original_plan_sha256=d.sha(OUT/'plan.json'),
        original_worker_sha256=d.sha(original),
        pre_generation_amendment='Owned worker stopped during download with no baseline files. CF-only logical supplement status mapping corrected uniformly before any generation. No native or intervention outputs used.',
        counterfactual_grading='Preserve original source grades. Only when CF logical gold is necessarily_true and lure is undetermined, reverse the inherited supplemental correct/lure labels. Original task labels and primary recognized logical answers are unchanged.')
    d.dump(OUT/'plan_v2.json',plan)
    with zipfile.ZipFile(OUT/'amendment_v2.zip','x',compression=zipfile.ZIP_DEFLATED)as z:
        z.write(target,'worker_cf_v2.py');z.write(OUT/'plan_v2.json','plan_v2.json')
    start="""from pathlib import Path
import zipfile,hashlib,subprocess,sys,json
r=Path('/content/ctor_causal_20261108');p=Path('/content/ctor_causal_amendment_v2.zip')
assert hashlib.sha256(p.read_bytes()).hexdigest()==BUNDLE_SHA
assert not list((r/'runs').glob('*/baseline.jsonl'))
assert not(r/'plan_v2.json').exists()
with zipfile.ZipFile(p)as z:
 assert set(z.namelist())=={'worker_cf_v2.py','plan_v2.json'}
 z.extractall(r)
f=(r/'worker_cf_v2.log').open('w')
p=subprocess.Popen([sys.executable,str(r/'worker_cf_v2.py')],cwd=r,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps({'started_v2':True,'pid':p.pid,'no_prior_generations':True}))
""".replace('BUNDLE_SHA',repr(d.sha(OUT/'amendment_v2.zip')))
    (OUT/'start_v2.py').write_text(start,encoding='utf-8')
    print('CF-aware executor frozen before generation')


if __name__=='__main__':main()
