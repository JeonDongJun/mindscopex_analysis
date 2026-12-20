from pathlib import Path
import collections,hashlib,json,shutil,zipfile
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/ct_or_clear_v03_qwen_sae_20261115'
WS=ROOT/'_workspace/ct_or_clear_v03_qwen_sae_20261115'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def main():
    OUT.mkdir(exist_ok=True);bundle=WS/'bundle';bundle.mkdir(exist_ok=True)
    datafile=ROOT/'experiments/assets/ct_or_clear_v03_20261115/dataset.json'
    assert sha(datafile)=='07e241427bd467cae8f2c0047643cfc51cf427e1e57757ca9de07ab0fbf05f93'
    data=read(datafile);worlds=[w for w in data['worlds']if w['partition']=='new_discovery'];cases=[c for c in data['cases']if c['partition']=='new_discovery'];assert len(worlds)==480
    splits={};groups={}
    for family in sorted({w['family']for w in worlds}):
        contexts=sorted({w['context_family_id']for w in worlds if w['family']==family},key=lambda v:hashlib.sha256(('ctclear-v03-qwen-split1115|'+family+'|'+v).encode()).hexdigest());assert len(contexts)==4
        groups[family]={'train':contexts[:3],'validation':contexts[3:]}
        for w in worlds:
            if w['family']==family:splits[w['world_id']]='validation'if w['context_family_id']==contexts[-1]else'train'
    assert collections.Counter(splits.values())=={'train':360,'validation':120}
    dump(bundle/'dataset.json',{'name':data['name'],'source_sha256':sha(datafile),'worlds':worlds,'cases':cases,'partition':'new_discovery','holdout_physically_absent':True})
    worker=ROOT/'experiments/jobs/ct_or_clear_v03_qwen_native_20261115.py';shutil.copy2(worker,bundle/'worker.py')
    old=read(ROOT/'results/ct_or_observed_causal_20261108/plan_v2.json')
    plan={'study':'CT-OR Clear v0.3.0-dev native Qwen OFF discovery baseline','date':'2026-11-15','source_dataset_sha256':sha(datafile),'dataset_sha256':sha(bundle/'dataset.json'),'worker_sha256':sha(bundle/'worker.py'),'model_order':['27b','9b'],'models':{k:old['models'][k]for k in['27b','9b']},'software':{'transformers':'5.21.0','accelerate':'1.15.0','huggingface_hub':'1.33.0','numpy':'2.4.6'},'system':'Answer using the supplied records and rules. End with FINAL: followed only by the requested number, name, or comma-separated labels. Keep the answer concise.','max_new_tokens':64,'thinking':False,'do_sample':False,'dtype':'bfloat16','quantization':False,'CPU_offload':False,'TF32':False,'world_splits':splits,'context_splits':groups,'baseline_cases':'Variant0 C/T,all480discoveryworlds independently. Hashorder interleaves C/T. No condition is presented alongside another.','capture':'All64/32 postblock residualstates at user_end and prompt_end. No layer selected by FVU.','grading':'Exact normalized fraction/entity/set on FINAL terminal line, or standalone exact answer; visible thinking/truncated/empty not lure.','holdout_policy':'240new_template_holdout physically absent in bundle; no holdout generation before separately frozen joint causal policy and rootrelease.','causal_followup':'Separate discovery-only selection plan after actual TSP counts; all-layer causal screen/full canonical sequence LLR, officialSAE shortlist, generatedC/T/CF validation, no firsttoken proxy.','legacy_results':'OldCT-OR andold6exposedcases are not v0.3 results.'}
    assert not(OUT/'baseline_plan.json').exists(),'Immutable stage already prepared'
    dump(OUT/'baseline_plan.json',plan);shutil.copy2(OUT/'baseline_plan.json',bundle/'baseline_plan.json')
    p=WS/'baseline_bundle.zip'
    with zipfile.ZipFile(p,'w',zipfile.ZIP_DEFLATED)as z:
        for f in bundle.iterdir():z.write(f,f.name)
    receipt={'bundle_sha256':sha(p),'plan_sha256':sha(OUT/'baseline_plan.json'),'bytes':p.stat().st_size,'discovery_worlds':480,'heldout_uploaded':0};dump(OUT/'baseline_preparation.json',receipt)
    print(json.dumps(receipt))
if __name__=='__main__':main()
