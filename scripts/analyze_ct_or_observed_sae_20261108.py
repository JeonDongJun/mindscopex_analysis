"""Fixed discovery selection, heldout profiles, reconstruction diagnostics."""
import argparse,csv,hashlib,html,json,math,sys,zipfile
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.ct_or_sae_observed_math_20261108 import select,contrast,describe,holm,sparse_rows


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,x):
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def csvout(p,rows):
    if not rows:return
    columns=list(dict.fromkeys(k for r in rows for k in r))
    with Path(p).open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,columns);w.writeheader()
        for row in rows:w.writerow({k:json.dumps(v,ensure_ascii=False)if isinstance(v,(dict,list))else v for k,v in row.items()})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',default='results/ct_or_observed_sae_20261108')
    parser.add_argument('--snapshot');parser.add_argument('--models',nargs='+');args=parser.parse_args()
    base=ROOT/args.root;recovered=base/(args.snapshot+'/recovered')if args.snapshot else base/'recovered'
    out=base/('report_'+'_'.join(args.models)if args.models else 'report');out.mkdir(exist_ok=True)
    manifest=read(recovered/'completed.json')
    plan=read(base/'plan.json');meta=read(base/'metadata.json')['models']
    assert sha(ROOT/'scripts/ct_or_sae_observed_math_20261108.py')==plan['feature_math_sha256']
    dataset_path=ROOT/'experiments/assets/cognitive_traps_frontier_observed_v1_1_20261108/complete_release/en/core.json'
    assert sha(dataset_path)==plan['dataset_sha256']
    dataset=read(dataset_path);all_types=sorted({c['family']for c in dataset['cases']})
    for name in('plan.json','catalog.json','metadata.json'):assert sha(base/name)==sha(recovered/name)
    for name,field in(('worker.py','worker_sha256'),('official_encoder.py','encoder_sha256'),('feature_math.py','feature_math_sha256')):
        assert sha(recovered/name)==plan[field]
    whole_complete=(recovered/'complete.json').exists()
    if args.models:
        assert all(k in meta for k in args.models)
        manifest['checkpoints']=[c for c in manifest['checkpoints']if c['model_key']in args.models]
        for key in args.models:
            actual={(c['layer'],c['top_k'])for c in manifest['checkpoints']if c['model_key']==key}
            assert actual=={(l,k)for l in range(meta[key]['layers'])for k in(50,100)}
        plan=dict(plan,model_order=args.models)
    else:
        complete=read(recovered/'complete.json')
        assert complete['complete']and complete['checkpoints']==len(manifest['checkpoints'])==320
        assert sha(recovered/'completed.json')==complete['manifest_sha256']
        assert len({c['checkpoint_id']for c in manifest['checkpoints']})==320
        for key,mm in meta.items():
            assert {(c['layer'],c['top_k'])for c in manifest['checkpoints']if c['model_key']==key}=={(l,k)for l in range(mm['layers'])for k in(50,100)}
    receipts=[];candidates=[];delta=[]
    for c in manifest['checkpoints']:
        for name,h in c['artifacts'].items():assert sha(recovered/name)==h['sha256']
        folder=recovered/'sae'/c['model_key']/f"k{c['top_k']}"/f"layer{c['layer']:02d}"
        r=read(folder/'receipt.json')
        with np.load(folder/'anchors.npz')as z:
            for split in ('discovery','evaluation'):
                mask=np.array([x['analysis_split']==split for x in meta[c['model_key']]['cases']])
                energy=float(z['hidden_energy_sq'][mask,0].astype('float64').sum())
                error=float(z['reconstruction_error_sq'][mask,0].astype('float64').sum())
                r[split+'_error_to_energy']=error/energy if energy else None
        receipts.append(r)
        candidates.extend(read(folder/'discovery_candidates.json')['candidates'])
        delta.extend([dict(r,**x)for x in read(folder/'contrast_reconstruction.json')['rows']])
    chosen=select(candidates)
    if not args.models:
        for key in plan['model_order']:
            earlier=base/f'report_{key}'/'frozen_selection.json'
            if earlier.exists():
                strip=lambda rr:[{k:v for k,v in r.items()if k!='selection_index'}for r in rr]
                assert strip([r for r in chosen if r['model_key']==key])==strip(read(earlier)['selected'])
    # Written and hashed BEFORE loading heldout coefficients. Selection never uses heldout metrics.
    frozen=out/'frozen_selection.json';payload={'plan_sha256':sha(base/'plan.json'),'selected':chosen,'selection_uses':'discovery only; fit filter before ranking'}
    if frozen.exists():assert read(frozen)==payload
    else:dump(frozen,payload)
    freeze_sha=sha(frozen)
    held=[];profiles=[];cache={}
    for c in chosen:
        key=c['model_key'];mm=meta[key];ww=[w for w in mm['worlds']if w['native_TSP']and w['analysis_split']=='evaluation'and w['family']==c['family']]
        bg=[w for w in mm['worlds']if w['native_TSP']and w['analysis_split']=='evaluation'and w['family']!=c['family']]
        path=recovered/'sae'/key/f"k{c['top_k']}"/f"layer{c['layer']:02d}"/'anchors.npz'
        if path not in cache:
            with np.load(path)as z:cache[path]=(z['indices'],z['values'],z['contribution_norm_over_hidden'])
        ids,vals,weighted=cache[path];fid=np.array([c['feature_id']]);row=dict(c,selection_sha256=freeze_sha)
        for anchor,prefix in((0,'evaluation'),(1,'user_end')):
            ratios,cv,tv=contrast(ids,vals,ww,fid,anchor);signed=c['sign']*ratios[:,0]
            row.update({prefix+'_'+k:v for k,v in describe(signed).items()})
            row[prefix+'_C_mean']=float(cv.mean())if len(ww)else None;row[prefix+'_T_mean']=float(tv.mean())if len(ww)else None
            wc=sparse_rows(ids,weighted,[w['indices']['control']for w in ww],fid,anchor)
            wt=sparse_rows(ids,weighted,[w['indices']['trap']for w in ww],fid,anchor)
            row[prefix+'_C_contribution_fraction_mean']=float(wc.mean())if len(ww)else None
            row[prefix+'_T_contribution_fraction_mean']=float(wt.mean())if len(ww)else None
            br=contrast(ids,vals,bg,fid,anchor)[0]
            row[prefix+'_background_mean_ratio']=float((c['sign']*br).mean())if len(bg)else None
            row[prefix+'_enrichment']=float(signed.mean()-(c['sign']*br).mean())if len(ww)and len(bg)else None
            row[prefix+'_background_n']=len(bg)
            row[prefix+'_enrichment_replicated']=bool(c['background_n']>=3 and c['discovery_enrichment']>=.1 and
                row[prefix+'_direction_replicated']and len(bg)>=3 and row[prefix+'_enrichment']>=.1)
            cfww=[w for w in ww if w['counterfactual_baseline_correct']]
            cf=sparse_rows(ids,vals,[w['indices']['counterfactual']for w in cfww],fid,anchor)
            row[prefix+'_CF_n']=len(cfww);row[prefix+'_CF_mean']=float(cf.mean())if len(cfww)else None
            for w,rval,cc,tt,wcc,wtt in zip(ww,signed,cv[:,0],tv[:,0],wc[:,0],wt[:,0]):
                cfval=sparse_rows(ids,vals,[w['indices']['counterfactual']],fid,anchor)[0,0]
                profiles.append({'selection_index':c['selection_index'],'model_key':key,'family':c['family'],'feature_namespace':c['feature_namespace'],
                    'world_id':w['world_id'],'anchor':anchor,'C':float(cc),'T':float(tt),'CF':float(cfval),'signed_ratio':float(rval),
                    'C_contribution_fraction':float(wcc),'T_contribution_fraction':float(wtt),
                    'CF_baseline_correct':w['counterfactual_baseline_correct']})
        held.append(row)
    adj=holm([r['evaluation_sign_p']for r in held])
    for r,p in zip(held,adj):
        r['evaluation_Holm_p']=float(p);r['evaluation_Holm_significant']=bool(p<=.05)
        r['replicated_and_eval_fit']=r['evaluation_direction_replicated']and r['evaluation_fit']['qualified']
    # Merge duplicate branch selections for counts; keep all branch-specific tests in CSV.
    unique={}
    for r in held:
        ident=(r['model_key'],r['family'],r['feature_namespace'],r['direction'])
        if ident not in unique:unique[ident]=dict(r,branches=[r['branch']])
        elif r['branch']not in unique[ident]['branches']:unique[ident]['branches'].append(r['branch'])
    ur=list(unique.values());coverage=[];modelrows=[];variants=[]
    for key in plan['model_order']:
        mm=meta[key];rr=[r for r in ur if r['model_key']==key];fits=[r for r in receipts if r['model_key']==key]
        for family in all_types:
            ww=[w for w in mm['worlds']if w['family']==family and w['native_TSP']]
            captured=sum(w['family']==family for w in mm['worlds'])
            counts=Counter(w['analysis_split']for w in ww);fr=[r for r in rr if r['family']==family]
            rep=[r for r in fr if r['evaluation_direction_replicated']]
            raw_candidates=[r for r in candidates if r['model_key']==key and r['family']==family]
            qualified_candidates=[r for r in raw_candidates if r['discovery_fit_qualified']]
            status=('no_saved_source_cohort'if not captured else 'no_native_TSP_in_source_cohort'if not ww else
                'insufficient_discovery_TSP'if counts['discovery']<3 else
                'no_discovery_contrast_candidate'if not raw_candidates else
                'reconstruction_gate_excluded_candidates'if not qualified_candidates else
                'insufficient_evaluation_TSP'if counts['evaluation']<2 else
                'heldout_direction_replicated'if rep else 'no_heldout_direction_replication')
            cov={'model_key':key,'family':family,'source_cohort_worlds':captured,'discovery_TSP':counts['discovery'],'evaluation_TSP':counts['evaluation'],'exploratory_only_TSP':counts['exploratory_only'],
                'discovery_supported':counts['discovery']>=3,'status':status,
                'candidate_rows_before_fit_filter':len(raw_candidates),'candidate_rows_after_fit_filter':len(qualified_candidates),
                'selected_feature_type_coordinates':len(fr),
                'replicated_feature_type_coordinates':len(rep),'replicated_fit_qualified':sum(r['replicated_and_eval_fit']for r in fr),
                'replicated_control_high':sum(r['direction']=='control_high'for r in rep),'replicated_trap_high':sum(r['direction']=='trap_high'for r in rep)}
            coverage.append(cov)
        modelrows.append({'model_key':key,'source_worlds':len(mm['worlds']),'native_TSP':sum(w['native_TSP']for w in mm['worlds']),
            'checkpoints':len(fits),'discovery_fit_qualified':sum(r['discovery_fit_qualified']for r in fits),
            'evaluation_fit_qualified':sum(r['evaluation_fit']['qualified']for r in fits),
            'supported_types':sum(c['discovery_supported']for c in coverage if c['model_key']==key),
            'selected_unique_coordinates':len({r['feature_namespace']for r in rr}),'selected_feature_type_coordinates':len(rr),
            'evaluation_supported_feature_type_coordinates':sum(r['evaluation_n']>=2 for r in rr),
            'replicated_feature_type_coordinates':sum(r['evaluation_direction_replicated']for r in rr),
            'replicated_unique_coordinates':len({r['feature_namespace']for r in rr if r['evaluation_direction_replicated']}),
            'replicated_types':sorted({r['family']for r in rr if r['evaluation_direction_replicated']}),
            'replicated_and_eval_fit':sum(r['replicated_and_eval_fit']for r in rr),
            'replicated_direction_and_enrichment':sum(r['evaluation_enrichment_replicated']for r in rr),
            'Holm_significant':sum(r['evaluation_Holm_significant']for r in rr),'target_repo_matches':fits[0]['target_repo_matches']})
        for k in(50,100):
            vv=[r for r in rr if r['top_k']==k];ff=[r for r in fits if r['top_k']==k]
            variants.append({'model_key':key,'top_k':k,'d_sae':ff[0]['d_sae'],'checkpoints':len(ff),
                'discovery_fit_qualified':sum(r['discovery_fit_qualified']for r in ff),
                'qualified_layers':[r['layer']for r in sorted(ff,key=lambda r:r['layer'])if r['discovery_fit_qualified']],
                'selected_feature_type_coordinates':len(vv),'replicated_feature_type_coordinates':sum(r['evaluation_direction_replicated']for r in vv),
                'replicated_and_eval_fit':sum(r['replicated_and_eval_fit']for r in vv)})
    # Examples are descriptive after frozen selection; never used for tuning.
    examples=[]
    for key in plan['model_order']:
        baseline={r['case_id']:r for r in map(json.loads,(ROOT/'results/ct_or_observed_causal_20261108/recovered/runs'/key/'baseline.jsonl').read_text(encoding='utf-8').splitlines())}
        for family in sorted({r['family']for r in ur if r['model_key']==key}):
            options=[r for r in ur if r['model_key']==key and r['family']==family]
            options.sort(key=lambda r:(not r['replicated_and_eval_fit'],-(r['evaluation_mean_ratio']or 0),r['feature_namespace']))
            r=options[0];ww=[w for w in meta[key]['worlds']if w['native_TSP']and w['analysis_split']=='evaluation'and w['family']==family]
            ex=dict(r,examples=[])
            for w in ww[:2]:
                q={'world_id':w['world_id'],'CF_baseline_correct':w['counterfactual_baseline_correct']}
                for role,idx in w['indices'].items():
                    c=meta[key]['cases'][idx];b=baseline[c['case_id']];q[role]={'question':c['question'],'response':b['response'],'grade':b['grade']['outcome']}
                q['activation']=[p for p in profiles if p['selection_index']==r['selection_index']and p['world_id']==w['world_id']and p['anchor']==0]
                ex['examples'].append(q)
            examples.append(ex)
    prior_sites=[]
    for bank in read(ROOT/'results/ct_or_observed_causal_20261108/report/selected_banks.json')['banks']:
        intervention=bank.get('steering')
        if not intervention:continue
        layer,anchor=intervention['site']
        for fit in receipts:
            if fit['model_key']!=bank['model']or fit['layer']!=layer:continue
            dd=next((r for r in delta if r['checkpoint_id']==fit['checkpoint_id']and r['family']==bank['family']and r['anchor']==anchor),{})
            prior_sites.append({'model_key':bank['model'],'family':bank['family'],'prior_steering_layer':layer,
                'anchor':anchor,'prior_steering_fraction':intervention['fraction'],'top_k':fit['top_k'],
                'discovery_FVU':fit['discovery_FVU'],'discovery_fit_qualified':fit['discovery_fit_qualified'],
                'SAE_delta_cosine':dd.get('SAE_delta_cosine'),'relative_delta_error':dd.get('relative_delta_error')})
    summary={'complete':True,'whole_batch_complete':whole_complete,'SAE_checkpoints':len(receipts),'new_LLM_generations':0,'reasoning_mode':'OFF; reused saved baseline states','selection_sha256':freeze_sha,
        'reporting_script_sha256':sha(__file__),
        'dataset_types':all_types,'selected_branch_tests':len(held),'unique_feature_type_direction_coordinates':len(ur),'models':modelrows,'variants':variants,'coverage':coverage,
        'prior_steering_site_reconstruction':prior_sites,
        'caveats':['Source-TSP cohorts only; not all138 situations/all12types.','27B target repository matches; exact SAE training LLM revision unpublished.',
            '2B/9B/35B Base SAE transfer is exploratory.','Two anchors, not all tokens.','Discovery of activation differences is not a causal correction test.',
            'Descriptive heldout direction replication differs from Holm-corrected statistical evidence.']}
    dump(out/'summary.json',summary);dump(out/'selected_evaluation.json',{'rows':held});dump(out/'examples.json',{'examples':examples})
    csvout(out/'models.csv',modelrows);csvout(out/'SAE_variants.csv',variants);csvout(out/'coverage.csv',coverage);csvout(out/'selected_features.csv',held);csvout(out/'activation_profiles.csv',profiles)
    csvout(out/'SAE_fit_layers.csv',receipts);csvout(out/'contrast_reconstruction.csv',delta);csvout(out/'prior_steering_sites.csv',prior_sites)
    plots(out,receipts,delta,ur,plan)
    parts=['<!doctype html><meta charset="utf-8"><title>CT-OR SAE discovery</title><style>body{font:16px system-ui;max-width:1200px;margin:auto;padding:24px}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:8px}pre{white-space:pre-wrap}img{max-width:100%}</style>',
        '<h1>CT-OR v1.1.0: SAE feature discovery</h1><p>Fixed discovery/heldout splits. '+str(len(receipts))+' official SAEs. No SAE causal intervention performed.</p>',
        '<pre>'+html.escape(json.dumps(summary,ensure_ascii=False,indent=2))+'</pre>']
    for name in('SAE_fit_layers.png','SAE_contrast_reconstruction.png','SAE_candidates.png'):parts.append(f'<img src="{name}">')
    for e in examples:parts.append('<h2>'+html.escape(e['model_key']+' / '+e['family'])+'</h2><pre>'+html.escape(json.dumps(e,ensure_ascii=False,indent=2))+'</pre>')
    (out/'report.html').write_text('\n'.join(parts),encoding='utf-8')
    (out/'README.md').write_text('''# CT-OR v1.1.0 SAE discovery

Activation contrasts only; no SAE steering or patching answer correction was run.
Source: previously captured native OFF TSP cohorts, not the full138-situation panel.
Selected feature-type-direction counts deduplicate analysis branches; unique feature coordinates are reported separately.
Discovery: at least3 TSP worlds/type, signed contrast mean>=.2, at least2/3 positive.
Reconstruction gate precedes ranking: pooled discovery centered FVU<=1 and cosine>=.5.
Heldout direction replication is descriptive (at least2 worlds,2/3 positive, mean>=.2).
Holm-corrected sign tests are separate; templates/shared structure limit independence/generalization.
27B SAE target repository matches; exact SAE training LLM revision unpublished.
2B/9B/35B Base-SAE transfer is exploratory. Feature IDs are repository/revision/layer-specific.

models.csv / coverage.csv / SAE_variants.csv: counts and eligibility.
selected_features.csv: all branch-specific frozen selections and heldout results.
activation_profiles.csv: per-world C/T/CF coefficients and contribution fractions.
SAE_fit_layers.csv: pooled reconstruction metrics at both anchors.
contrast_reconstruction.csv / prior_steering_sites.csv: preservation of raw mean C-T.
frozen_selection.json: written and hashed before heldout coefficient queries.
examples.json / report.html: descriptive examples; not selected for tuning.

Notion: https://app.notion.com/p/4120df7843fe81aba09ad60da3d0dd4e
''',encoding='utf-8')
    with zipfile.ZipFile(out/'SAE_discovery_summary.zip','w',compression=zipfile.ZIP_DEFLATED)as z:
        for p in out.iterdir():
            if p.is_file()and p.suffix in('.json','.csv','.png','.html','.md'):z.write(p,p.name)
        for name in('plan.json','catalog.json','metadata.json'):z.write(base/name,name)
        z.write(recovered/'environment.json','environment.json')
        for name in('worker.py','official_encoder.py','feature_math.py'):z.write(recovered/name,'source/'+name)
        z.write(Path(__file__),'source/analyze.py')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


def plots(out,receipts,delta,unique,plan):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,2,figsize=(13,8),constrained_layout=True)
    for a,key in zip(ax.flat,plan['model_order']):
        for k,color in((50,'#2563eb'),(100,'#ea580c')):
            rr=sorted([r for r in receipts if r['model_key']==key and r['top_k']==k],key=lambda r:r['layer'])
            a.plot([r['layer']for r in rr],[r['discovery_FVU']for r in rr],label=f'K{k} discovery',color=color)
            a.plot([r['layer']for r in rr],[r['evaluation_fit']['FVU']for r in rr],ls='--',alpha=.6,color=color,label=f'K{k} heldout')
        a.axhline(1,color='grey',ls=':');a.set_yscale('log');a.set_title(key+' (target repo match)'if key=='27b'else key+' (Base SAE transfer)');a.set_xlabel('Decoder layer (zero-indexed)');a.set_ylabel('Centered FVU, prompt_end');a.legend(fontsize=8)
    for a in list(ax.flat)[len(plan['model_order']):]:a.set_visible(False)
    fig.suptitle('SAE reconstruction quality: lower FVU is better');fig.savefig(out/'SAE_fit_layers.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(13,8),constrained_layout=True)
    for a,key in zip(ax.flat,plan['model_order']):
        for k,color in((50,'#2563eb'),(100,'#ea580c')):
            rr=[r for r in delta if r['model_key']==key and r['top_k']==k and r['anchor']==0 and r['n']>=3]
            for layer in sorted({r['layer']for r in rr}):
                vals=[r['SAE_delta_cosine']for r in rr if r['layer']==layer and r['SAE_delta_cosine']is not None]
                if vals:a.scatter([layer]*len(vals),vals,color=color,alpha=.2,s=12)
            layers=sorted({r['layer']for r in rr});means=[np.mean([r['SAE_delta_cosine']for r in rr if r['layer']==l and r['SAE_delta_cosine']is not None])for l in layers]
            a.plot(layers,means,color=color,label=f'K{k} type mean')
        a.set_ylim(-.1,1.02);a.set_title(key);a.set_xlabel('Decoder layer');a.set_ylabel('cos(raw mean C-T, reconstructed mean C-T)');a.legend(fontsize=8)
    for a in list(ax.flat)[len(plan['model_order']):]:a.set_visible(False)
    fig.suptitle('Does the SAE preserve the contrast direction? Discovery only');fig.savefig(out/'SAE_contrast_reconstruction.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5),constrained_layout=True);xs=np.arange(len(plan['model_order']))
    selected=[sum(r['model_key']==k for r in unique)for k in plan['model_order']]
    replicated=[sum(r['model_key']==k and r['evaluation_direction_replicated']for r in unique)for k in plan['model_order']]
    ax.bar(xs-.18,selected,.36,label='Selected feature-type-direction coordinates');ax.bar(xs+.18,replicated,.36,label='Heldout direction replicated')
    ax.set_xticks(xs,plan['model_order']);ax.set_ylabel('Count (branches deduplicated)');ax.legend(fontsize=9);ax.set_title('Activation candidates; not proven causal features');fig.savefig(out/'SAE_candidates.png',dpi=160);plt.close(fig)


if __name__=='__main__':main()
