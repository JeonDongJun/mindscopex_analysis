"""Keep final-block architectural controls separate from semantic-token evidence."""
from pathlib import Path
import collections,csv,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def lines(p):return[json.loads(s)for s in p.read_text(encoding='utf-8').splitlines()if s.strip()]if p.exists()else[]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def correct(r):return r['valid']and r['grade']['outcome']=='correct'
def csvout(p,rs):
    if not rs:return
    with p.open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rs for k in r)));w.writeheader();w.writerows(rs)
def main():
    base=ROOT/'results/ct_or_sae_semantic_20261114';src=base/'recovered';run=src/'run';out=base/'report';out.mkdir(exist_ok=True)
    done=read(run/'complete.json')
    for n,m in done['artifacts'].items():assert sha(run/n)==m['sha256']
    assert sha(src/'worker.py')==read(src/'spec.json')['worker_sha256']
    baseline={r['case_id']:r for r in lines(run/'baseline.jsonl')};worlds={w['world_id']:w for w in read(run/'revalidation.json')if w['fresh_TSP']}
    diagnostics=lines(run/'diagnostic.jsonl');addon=ROOT/'results/ct_or_sae_semantic_l62_20261114/recovered'
    addon_done=None
    if(addon/'run/complete.json').exists():
        addon_done=read(addon/'run/complete.json')
        for n,m in addon_done['artifacts'].items():assert sha(addon/'run'/n)==m['sha256']
        assert sha(addon/'worker.py')==read(addon/'spec.json')['worker_sha256']
        assert read(addon/'run/baseline_source.json')['state_sha256']==sha(run/'semantic_states.npz')
        for r in lines(addon/'run/diagnostic.jsonl'):r['addon']=True;diagnostics.append(r)
    group=collections.defaultdict(list)
    for r in diagnostics:
        architectural=r['layer']==63
        if architectural:assert r['generated_ids']==baseline[r['case_id']]['generated_ids'],'Final-block earlier-token edit unexpectedly changed output'
        r['architectural_negative_control']=architectural
        group[(r['family'],r['analysis_split'],r['layer'],r['top_k'],r['anchor'],r['condition'],architectural)].append(r)
    dd=[]
    for(fam,split,l,k,a,cond,negative),rs in sorted(group.items()):
        dd.append({'family':fam,'split':split,'layer':l,'top_k':k,'anchor':a,'condition':cond,'architectural_negative_control':negative,
            'trap_corrected':sum(correct(r)for r in rs),'n':len(rs),'oracle':True,'controls_intervened':False})
    csvout(out/'oracle_semantic.csv',dd)
    paired=[];gg=collections.defaultdict(dict)
    for r in lines(run/'steering.jsonl'):
        assert r['parent_selection_sha256']==read(src/'plan.json')['parent_selection_sha256']
        key=(r['world_id'],r['anchor']);assert r['role']not in gg[key];gg[key][r['role']]=r
    for(wid,anchor),rs in sorted(gg.items()):
        assert set(rs)=={'control','trap','counterfactual'};w=worlds[wid];cc=w['case_ids']
        t=correct(rs['trap']);c=correct(rs['control']);cf=correct(rs['counterfactual']);cfbase=correct(baseline[cc['counterfactual']]);l=rs['trap']['layer']
        if l==63:assert all(rs[role]['generated_ids']==baseline[cid]['generated_ids']for role,cid in cc.items())
        paired.append({'world_id':wid,'family':w['family'],'split':w['analysis_split'],'anchor':anchor,'layer':l,'architectural_negative_control':l==63,
            'corrected_and_control_kept':int(t and c),'control_damaged':int(not c),'CF_baseline_correct':int(cfbase),'CF_damaged':int(cfbase and not cf),
            'strict_joint':int(cfbase and t and c and cf)})
    csvout(out/'paired.csv',paired);summary=[]
    for fam,split,anchor in sorted({(r['family'],r['split'],r['anchor'])for r in paired}):
        rr=[r for r in paired if(r['family'],r['split'],r['anchor'])==(fam,split,anchor)]
        summary.append({'family':fam,'split':split,'anchor':anchor,'layer':rr[0]['layer'],'architectural_negative_control':rr[0]['architectural_negative_control'],'n':len(rr),
            **{k:sum(r[k]for r in rr)for k in('corrected_and_control_kept','control_damaged','CF_baseline_correct','CF_damaged','strict_joint')}})
    csvout(out/'steering_summary.csv',summary)
    align=read(src/'token_alignment_audit.json')
    result={'complete':True,'counts':done['counts'],'addon_counts':addon_done['counts']if addon_done else None,'source_worlds':len(worlds),
        'semantic_anchor_tokens':len(align),'exact_character_boundaries':sum(r['boundary_exact']for r in align),'baseline_equivalence':read(run/'baseline_equivalence.json'),
        'oracle':dd,'steering':summary,'architecture_caveat':'Post-final-block layer63 changes at earlier premise tokens have no downstream cross-token path to final prompt readout or already-computed layer63 KV cache. These are architectural negative controls, not evidence that premise locations never matter. Layer62 has a remaining layer63 attention path. No L63 SAE feature IDs were reused as L62 feature IDs.'}
    (out/'summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    (out/'README.md').write_text('# SAE semantic-token pilot — 2026-11-14\n\n'+result['architecture_caveat']+'\n\nFull oracle rows: oracle_semantic.csv. Fixed-vector C/T/CF rows: steering_summary.csv. Repeated positions/SAEs are conditions on the same12worlds, not additional independent situations.\n',encoding='utf-8')
    print(json.dumps({'counts':done['counts'],'addon_counts':result['addon_counts'],'alignment':f"{result['exact_character_boundaries']}/{len(align)}",'steering':summary}))
if __name__=='__main__':main()
