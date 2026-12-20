"""Verified development only: outcome summaries and deterministic training raw seeds."""
from pathlib import Path
import collections,hashlib,json
R=Path(__file__).resolve().parents[1];O=R/'results/ct_or_clear_v041_9b_causal_20261115';V=O/'verified_remote'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
path=V/'run/baseline/baseline.jsonl';rows=[json.loads(line) for line in path.read_text().splitlines()]
assert len(rows)==560 and (V/'run/baseline/complete.json').exists(),'Wait for all verified dev responses'
assert not any(r['analysis_split']=='evaluation' for r in rows)
ds=read(R/'_workspace/ct_or_clear_v041_9b_causal_20261115/bundle/dataset.json');cases={c['case_id']:c for c in ds['cases']}
by={}
for row in rows:by.setdefault(row['world_id'],{})[row['role']]=row
correct=lambda r:r['valid'] and r['grade']['outcome']=='correct'
tsp=[wid for wid,p in by.items() if correct(p['control']) and p['trap']['valid'] and p['trap']['grade']['outcome']=='lure']
counts=collections.Counter((by[wid]['trap']['analysis_split'],by[wid]['trap']['family']) for wid in tsp)
families=sorted({p['trap']['family'] for p in by.values()})
summary={'scope':'dev560 only; locked eval0','worlds':140,'inputs':560,'TSP_worlds':tsp,'by_family':{f:{s:counts[(s,f)] for s in ('train','validation')} for f in families},'outcomes':dict(collections.Counter(r['analysis_split']+'|'+r['role']+'|'+r['grade']['outcome'] for r in rows)),'baseline_sha256':sha(path)}
dump(O/'development_baseline_summary.json',summary)
def train_groups(family):return {cases[by[wid]['trap']['case_id']]['template_group_id'] for wid in tsp if by[wid]['trap']['family']==family and by[wid]['trap']['analysis_split']=='train'}
ordered=sorted([f for f in families if counts[('train',f)]],key=lambda f:(-counts[('train',f)],-len(train_groups(f)),f))[:2]
selected=[];proof={}
for family in ordered:
    worlds=sorted([wid for wid in tsp if by[wid]['trap']['family']==family and by[wid]['trap']['analysis_split']=='train'],key=lambda wid:hashlib.sha256(('ct_or_v041_9b_raw_seed_1115|'+wid).encode()).hexdigest())
    limit=4 if len(ordered)==1 else 2
    chosen=[];contexts=set()
    for wid in worlds:
        context=cases[by[wid]['trap']['case_id']]['template_group_id']
        if context not in contexts:chosen.append(wid);contexts.add(context)
        if len(chosen)==limit:break
    for wid in worlds:
        if len(chosen)==limit:break
        if wid not in chosen:chosen.append(wid)
    selected.extend(chosen);proof[family]={'training_TSP':counts[('train',family)],'training_template_groups':len(train_groups(family)),'chosen_worlds':chosen,'chosen_template_groups':sorted(contexts),'same_group_fallback_used':len(chosen)>len(contexts)}
job={'stage':'raw','root_release':False,'audit_release':False,'world_ids':selected,'baseline_sha256':sha(path),'selection_rule':'Training TSP families descending count, descending distinct train template groups, lexical family tie. Worlds sha256(ct_or_v041_9b_raw_seed_1115|world_id) ascending with distinct template groups preferred. Max2/family or4 if onlyonefamily. Validation/evaluation responses do not choose raw seeds.','selection_proof':proof}
dump(O/'proposed_raw_job.json',job)
print(json.dumps({'dev_TSP_by_family':summary['by_family'],'proposed_raw_worlds':selected,'baseline_sha256':sha(path)}))
