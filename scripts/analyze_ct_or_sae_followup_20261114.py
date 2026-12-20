"""Analyze completed or explicitly partial 27B SAE follow-up artifacts."""
from pathlib import Path
import argparse,collections,csv,hashlib,json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'results/ct_or_sae_followup_20261114'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def lines(p):return[json.loads(s)for s in Path(p).read_text(encoding='utf-8').splitlines()if s.strip()]if Path(p).exists()else[]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def correct(r):return r['valid']and r['grade']['outcome']=='correct'
def csvout(p,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--partial',action='store_true');a=p.parse_args()
    src=BASE/'recovered';run=src/'run';out=BASE/'report';out.mkdir(exist_ok=True)
    complete=read(run/'complete.json')if(run/'complete.json').exists()else None
    if not a.partial:assert complete and complete['complete']
    if complete:
        for n,m in complete['artifacts'].items():assert sha(run/n)==m['sha256']and(run/n).stat().st_size==m['bytes']
    for n,h in read(src/'plan.json')['input_hashes'].items():assert sha(src/n)==h
    assert sha(src/'worker.py')==read(src/'plan.json')['worker_sha256']
    baseline={r['case_id']:r for r in lines(run/'baseline.jsonl')}
    rv=read(run/'revalidation.json');ww={w['world_id']:w for w in rv if w['fresh_TSP']}
    diagnostic=lines(run/'diagnostic.jsonl');groups=collections.defaultdict(list)
    for r in diagnostic:groups[(r['family'],r['analysis_split'],r['site_id'],r['condition'])].append(r)
    diagnostics=[]
    for(fam,split,site,cond),rs in sorted(groups.items()):
        assert len({r['world_id']for r in rs})==len(rs)
        diagnostics.append({'family':fam,'split':split,'site_id':site,'condition':cond,'n':len(rs),'trap_corrected':sum(correct(r)for r in rs),
            'oracle':True,'controls_intervened':False,'median_actual_fraction':float(np.median([r['edit']['fraction']for r in rs]))})
    csvout(out/'oracle_diagnostics.csv',diagnostics)
    if diagnostics:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,2,figsize=(11,7),sharey=True)
        order=['oracle_SAE_top1','oracle_SAE_top4','oracle_SAE_top16','oracle_SAE_top64','oracle_SAE_full']
        for row,fam in enumerate(('belief_bias','conditional_direction')):
            for col,k in enumerate((50,100)):
                ax=axes[row,col]
                ss=[s for s in read(src/'sites.json')['sites']if s['family']==fam and s['top_k']==k]
                for s in ss:
                    rr={r['condition']:r for r in diagnostics if r['site_id']==s['id']and r['split']=='evaluation'}
                    if not all(c in rr for c in order):continue
                    label=f"L{s['layer']} {'prompt end'if s['anchor']==0 else'user end'}"
                    y=[rr[c]['trap_corrected']/rr[c]['n']for c in order]
                    line,=ax.plot(range(len(order)),y,marker='o',label=label)
                    ax.axhline(rr['oracle_raw']['trap_corrected']/rr['oracle_raw']['n'],color=line.get_color(),ls='--',alpha=.65)
                ax.set_title(f'{fam} — K{k}');ax.set_xticks(range(5),['1','4','16','64','Full code'])
                ax.set_ylim(-.05,1.05);ax.grid(alpha=.2);ax.legend(fontsize=8)
                if col==0:ax.set_ylabel('Oracle trap correction fraction')
                if row==1:ax.set_xlabel('Number of transplanted SAE coefficients')
        fig.suptitle('27B SAE-code oracle diagnostic — exposed evaluation situations\nDashed lines: full residual patch at the same site; controls not intervened',fontsize=11)
        fig.tight_layout(rect=(0,0,1,.91));fig.savefig(out/'SAE_oracle_patch_diagnostic.png',dpi=180);plt.close(fig)
    evaluation=lines(run/'evaluation.jsonl');eg=collections.defaultdict(dict)
    frozen=sha(run/'frozen_selection.json')if(run/'frozen_selection.json').exists()else None
    for r in evaluation:
        assert r['selection_sha256']==frozen
        assert r['analysis_split']=='evaluation'and not r['oracle']
        k=(r['condition'],r['world_id']);assert r['role']not in eg[k];eg[k][r['role']]=r
    paired=[]
    for(cond,wid),roles in sorted(eg.items()):
        if set(roles)!={'control','trap','counterfactual'}:
            if a.partial:continue
            raise ValueError('Incomplete paired evaluation')
        w=ww[wid];cc=w['case_ids'];cfbase=correct(baseline[cc['counterfactual']])
        t=correct(roles['trap']);c=correct(roles['control']);cf=correct(roles['counterfactual'])
        paired.append({'condition':cond,'world_id':wid,'family':w['family'],'trap_corrected':int(t),'control_correct':int(c),
            'corrected_and_control_kept':int(t and c),'control_damaged':int(not c),'CF_baseline_correct':int(cfbase),
            'CF_after_correct':int(cf),'CF_damaged':int(cfbase and not cf),'strict_eligible':int(cfbase),'strict_joint':int(cfbase and t and c and cf)})
    csvout(out/'paired.csv',paired)
    policies=[]
    for cond in sorted({r['condition']for r in paired}):
        rr=[r for r in paired if r['condition']==cond];policies.append({'condition':cond,'n':len(rr),**{k:sum(r[k]for r in rr)for k in('trap_corrected','corrected_and_control_kept','control_damaged','CF_baseline_correct','CF_damaged','strict_eligible','strict_joint')}})
    csvout(out/'policies.csv',policies)
    if policies:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        order=['SAE_natural','raw_matched_norm','SAE_negative','random_direction_1114','random_direction_2114','random_direction_3114']
        table={r['condition']:r for r in policies};labels=['SAE natural','Raw matched','SAE negative','Random 1114','Random 2114','Random 3114']
        rr=[table[k]for k in order];vals=[r['corrected_and_control_kept']/r['n']for r in rr]
        fig,ax=plt.subplots(figsize=(9,4.5));bars=ax.bar(labels,vals,color=['#267ca8','#707b83','#b97268','#bcc3c7','#bcc3c7','#bcc3c7'])
        for bar,r in zip(bars,rr):ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+.025,f"{r['corrected_and_control_kept']}/{r['n']}",ha='center')
        ax.set_ylim(0,1.13);ax.set_ylabel('Trap corrected AND control correct')
        ax.set_title('27B: frozen discovery-selected natural SAE steering\nTwo types, six previously exposed evaluation situations; exploratory')
        ax.text(.01,-.2,'SAE natural: control damage 0/6; baseline-correct CF damage 0/6.\nSixteen decoder features/type; no claim of statistical superiority.',transform=ax.transAxes,fontsize=9)
        fig.tight_layout();fig.savefig(out/'SAE_natural_steering.png',dpi=180,bbox_inches='tight');plt.close(fig)
    families=[]
    for fam in sorted({r['family']for r in paired}):
        rr=[r for r in paired if r['family']==fam and r['condition']=='SAE_natural']
        families.append({'family':fam,'n':len(rr),**{k:sum(r[k]for r in rr)for k in('corrected_and_control_kept','control_damaged','CF_baseline_correct','CF_damaged','strict_joint')}})
    csvout(out/'families.csv',families)
    examples=[]
    for row in paired:
        if row['condition']!='SAE_natural' or not row['corrected_and_control_kept']:continue
        roles=eg[(row['condition'],row['world_id'])];w=ww[row['world_id']]
        examples.append({'world_id':w['world_id'],'family':w['family'],'question':next(c for c in read(src/'cases.json')['cases']if c['case_id']==w['case_ids']['trap'])['question'],
            'baseline':{role:baseline[cid]['response']for role,cid in w['case_ids'].items()},'steered':{role:r['response']for role,r in roles.items()},'trap_readback':roles['trap']['edit']})
    dump(out/'examples.json',examples)
    screen=read(src/'all_layer_screen.json')['rows']
    dump(out/'summary.json',{'complete':bool(complete),'counts':complete['counts']if complete else None,'source_worlds':len(rv),'fresh_TSP':len(ww),
        'fresh_discovery':sum(w['analysis_split']=='discovery'for w in ww.values()),'fresh_evaluation':sum(w['analysis_split']=='evaluation'for w in ww.values()),
        'screen_rows':len(screen),'screen_all_layers':len({r['layer']for r in screen}),'causal_sites':len(read(src/'sites.json')['sites']),
        'policies':policies,'families':families,'oracle_diagnostics':diagnostics,'selection':read(run/'frozen_selection.json')if frozen else None,
        'limitations':read(src/'plan.json')['limitations']})
    # Retain every generated answer; no cherry-picked successful-only table.
    for name in('baseline','diagnostic','discovery','evaluation'):
        rr=lines(run/(name+'.jsonl'))
        csvout(out/(name+'_responses.csv'),[{k:r.get(k)for k in('case_id','family','role','analysis_split','condition','site_id','config_id','world_id','response','valid')}|{'outcome':r['grade']['outcome']}for r in rr])
    text=['# 27B SAE follow-up — 2026-11-14','',f"Status: {'complete'if complete else 'PARTIAL'}; fresh TSP {len(ww)}/{len(rv)}.",'',
        'Oracle diagnostic rows transplant paired control information and are not deployable steering. Natural-dose evaluation uses only frozen discovery mean code differences and never reads paired evaluation controls.',
        '','| Condition | Corrected + control kept | Control damage | Previously correct CF damage |','|---|---:|---:|---:|']
    for r in policies:text.append(f"| {r['condition']} | {r['corrected_and_control_kept']}/{r['n']} | {r['control_damaged']}/{r['n']} | {r['CF_damaged']}/{r['CF_baseline_correct']} |")
    text+=['','Full oracle/site/split results: oracle_diagnostics.csv. Every response is included in *_responses.csv.','',*['- '+s for s in read(src/'plan.json')['limitations']]]
    (out/'README.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(json.dumps({'complete':bool(complete),'fresh_TSP':len(ww),'policies':policies,'counts':complete['counts']if complete else None}))
if __name__=='__main__':main()
