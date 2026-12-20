"""Discovery-freeze, then descriptive heldout checks on actual rewritten TSPs."""
from __future__ import annotations
import argparse
import csv
import hashlib
import html
import json
from collections import Counter,defaultdict
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import cognitive_traps_rewrite_contrast_math_20261105 as math
OUT=ROOT/'results/cognitive_traps_rewrite_tsp_features_20261105'
OLD=ROOT/'results/cognitive_traps_type_features_20261103'
MODELS=('2b','9b','27b','35ba3b')
ROLES=math.ROLES
LABELS={'sum_difference':'합계·차이','denominator_switch':'분모 전환','irrelevant_number':'무관한 수치','work_rate':'개인·팀 작업률','sequential_percentage':'연속 백분율','conditional_direction':'조건문의 방향','belief_bias':'범주 포함 관계','false_premise':'거짓 전제','quantifier_scope':'양화사 범위','reported_claim':'발언·사실 출처','state_tracking':'상태 갱신','base_rate':'기저율·조건부 비율'}


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,x,exclusive=False):
    with Path(p).open('x' if exclusive else 'w',encoding='utf-8') as f:f.write(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def csv_write(p,rows):
    if not rows:return
    with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
        fields=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def checked(entry,suffix,base=OUT):
    name=next(p for p in entry['artifacts'] if p.endswith('/'+suffix));path=base/name
    assert sha(path)==entry['artifacts'][name]['sha256'],name
    return path


def designs():
    cohorts=read(OUT/'cohorts.json')['models'];result={}
    for model in MODELS:
        meta=read(OUT/'runs'/model/'capture_metadata.json');lookup={c['case_id']:c['index'] for c in meta['cases']}
        assert len(lookup)==700
        result[model]=[dict(w,indices=[lookup[w['case_ids'][role]] for role in ROLES]) for w in cohorts[model]]
        check=read(OUT/'runs'/model/'behavior_reproduction.json')
        assert check['status']=='PASS' and check['full_token_checks']==4*sum(w['strict_TSP'] for w in result[model])
        assert all(r['passed'] for r in check['rows'])
    return result


def frozen_recipe():
    plan=read(OUT/'sae_plan.json')
    assert sha(Path(math.__file__))==plan['contrast_math_sha256']
    return plan


def discover():
    plan=frozen_recipe();worlds=designs();entries=read(OUT/'sae_completed.json')['checkpoints'];assert len(entries)==320
    assert not (OUT/'feature_selection_frozen.json').exists()
    candidates=[];coverage=[];fits=[]
    for number,entry in enumerate(entries,1):
        receipt=read(checked(entry,'receipt.json'));p=checked(entry,'anchors.npz')
        with np.load(p) as z:
            assert z['indices'].shape[:2]==(700,2)
            rows,status=math.discover_checkpoint(z['indices'],z['values'],[w for w in worlds[receipt['model_key']] if w['analysis_split']=='discovery'],receipt)
        candidates.extend(rows);coverage.extend(status);fits.append(receipt)
        if number%40==0:print(json.dumps({'discovered_checkpoints':number,'of':320,'layer_candidates':len(candidates)}),flush=True)
    selected=math.select_candidates(candidates)
    dump(OUT/'discovery_layer_candidates.json',{'candidates':candidates})
    csv_write(OUT/'checkpoint_type_coverage.csv',coverage);csv_write(OUT/'SAE_fit.csv',fits)
    dump(OUT/'feature_selection_frozen.json',{'status':'frozen_before_new_heldout_TSP_activation_checks','selected':selected,'sae_plan_sha256':sha(OUT/'sae_plan.json'),'contrast_math_sha256':sha(Path(math.__file__)),'analysis_sha256':sha(__file__),'sparse_manifest_sha256':sha(OUT/'sae_completed.json'),'selection_uses':'strict TSP discovery worlds, optional same-type all-four-correct discovery background, discovery fit only','heldout_activations_used_for_ranking':False},exclusive=True)
    print(json.dumps({'selected_rows':len(selected),'unique_namespaces':len({r['feature_namespace'] for r in selected}),'models':dict(Counter(r['model_key'] for r in selected))}),flush=True)


def original_diagnostics(feature,worlds,new_coefficients):
    """Predeclared secondary original-version comparison, never used to select."""
    model=feature['model_key'];layer=feature['layer'];k=feature['top_k'];fid=feature['feature_id']
    old_entries=read(OLD/'sae_completed.json')['checkpoints'];entry=next(e for e in old_entries if e['checkpoint_id']==feature['checkpoint_id'])
    meta=read(OLD/'runs'/model/'capture_metadata.json')
    lookup={(c['scenario_id'],c['condition']):c['index'] for c in meta['cases']}
    with np.load(checked(entry,'anchors.npz',OLD)) as z:
        all_values=np.where(z['indices'][:,:, :]==fid,z['values'],0).sum(-1)
    with (ROOT/'results/cognitive_traps_tsp_steering_20261104/report/core360_all_worlds.csv').open(encoding='utf-8-sig',newline='') as f:
        behaviors={r['scenario_id']:r for r in csv.DictReader(f) if r['model']==model}
    records=[]
    for w,c in zip(worlds,new_coefficients,strict=True):
        old=behaviors[w['scenario_id']]
        ac=float(all_values[lookup[w['scenario_id'],'clean'],0]);at=float(all_values[lookup[w['scenario_id'],'trap'],0])
        original_ratio=math.ratios(ac,at).item();rewrite_ratio=math.ratios(c[0],c[2]).item()
        records.append({'scenario_id':w['scenario_id'],'original_clean_coefficient':ac,'original_trap_coefficient':at,'original_ratio':original_ratio,'rewritten_source_candidate_ratio':rewrite_ratio,'rewritten_minus_original_ratio':rewrite_ratio-original_ratio,'original_both_correct':old['clean_outcome']=='correct' and old['trap_outcome']=='correct','source_coefficient_abs_drift':abs(float(c[0])-ac),'source_positive_membership_same':bool(c[0]>0)==bool(ac>0)})
    return records


def validate():
    frozen_recipe();worlds=designs();path=OUT/'feature_selection_frozen.json';before=sha(path);freeze=read(path);selected=freeze['selected']
    assert not (OUT/'candidate_results.json').exists()
    entries={e['checkpoint_id']:e for e in read(OUT/'sae_completed.json')['checkpoints']}
    coeff=np.zeros((len(selected),700,2),dtype=np.float32)
    norms=np.zeros_like(coeff)
    for checkpoint in sorted({r['checkpoint_id'] for r in selected}):
        with np.load(checked(entries[checkpoint],'anchors.npz')) as z:
            ids=z['indices'];values=z['values'];contribution=z['contribution_norm_over_hidden']
            for r in [r for r in selected if r['checkpoint_id']==checkpoint]:
                hit=ids==r['feature_id'];coeff[r['selection_index']]=np.where(hit,values,0).sum(-1);norms[r['selection_index']]=np.where(hit,contribution,0).sum(-1)
    np.savez_compressed(OUT/'selected_feature_activations.npz',values=coeff,contribution_norm_over_hidden=norms)
    with (ROOT/'results/cognitive_traps_tsp_steering_20261104/report/rewrite175_all_worlds.csv').open(encoding='utf-8-sig',newline='') as f:behavior={(r['model'],r['scenario_id']):r for r in csv.DictReader(f)}
    results=[];pairs=[]
    for feature in selected:
        row=dict(feature);model=row['model_key'];f=row['family'];idx=row['selection_index'];a=coeff[idx]
        ww=[w for w in worlds[model] if w['family']==f]
        c=np.array([[a[case,0] for case in w['indices']] for w in ww]);r,margin=math.world_contrasts(c[:,:,None]);r=r[:,0];margin=margin[:,0]
        cuser=np.array([[a[case,1] for case in w['indices']] for w in ww]);ur,um=math.world_contrasts(cuser[:,:,None]);ur=ur[:,0];um=um[:,0]
        split=np.array([w['analysis_split'] for w in ww]);tsp=np.array([w['strict_TSP'] for w in ww]);bg=np.array([w['all_four_correct'] for w in ww])
        for name,mask in [('discovery_TSP',tsp&(split=='discovery')),('heldout_TSP',tsp&(split=='direction_check')),('discovery_both_correct',bg&(split=='discovery')),('heldout_both_correct',bg&(split=='direction_check'))]:
            row[name]={'ratio':math.describe(r[mask]),'strong_margin':math.describe(margin[mask])}
        d=row['discovery_TSP']['ratio'];dm=row['discovery_TSP']['strong_margin']
        assert d['n']==row['discovery_n'] and d['positive']==row['discovery_positive'] and dm['positive']==row['discovery_strong_positive']
        assert abs(d['mean_ratio']-row['discovery_mean_ratio'])<1e-12
        h=row['heldout_TSP'];hn=h['ratio']['n']
        row['has_heldout_TSP']=hn>=3
        row['heldout_control_high_direction_reproduced']=row['has_heldout_TSP'] and h['ratio']['mean_ratio']>=.2 and h['strong_margin']['positive_fraction']>=2/3
        hb=row['heldout_both_correct']['ratio']
        row['heldout_enrichment_assessable']=hn>=3 and hb['n']>=3
        row['heldout_enrichment_gap']=h['ratio']['mean_ratio']-hb['mean_ratio'] if row['heldout_enrichment_assessable'] else None
        row['heldout_enrichment_reproduced']=row['heldout_control_high_direction_reproduced'] and row['heldout_enrichment_assessable'] and row['heldout_enrichment_gap']>=.1
        row['evidence_level']='case_level_only' if not row['has_heldout_TSP'] else ('heldout_direction_reproduced' if row['heldout_control_high_direction_reproduced'] else 'heldout_direction_not_reproduced')
        row['secondary_user_end_heldout_TSP']={'ratio':math.describe(ur[tsp&(split=='direction_check')]),'strong_margin':math.describe(um[tsp&(split=='direction_check')])}
        original=original_diagnostics(row,ww,c)
        omask=tsp&(split=='direction_check')&np.array([o['original_both_correct'] for o in original])
        row['secondary_original_both_correct_heldout_TSP_excess']=math.describe(np.array([o['rewritten_minus_original_ratio'] for o in original])[omask])
        row['secondary_original_source_positive_membership_matches']=sum(o['source_positive_membership_same'] for o in original)
        row['secondary_original_source_coefficient_max_abs_drift']=max(o['source_coefficient_abs_drift'] for o in original)
        results.append(row)
        for wi,w in enumerate(ww):
            b=behavior[model,w['scenario_id']]
            p={'selection_index':idx,'feature_namespace':row['feature_namespace'],'branch':row['branch'],'model':model,'family':f,'scenario_id':w['scenario_id'],'analysis_split':w['analysis_split'],'strict_TSP':w['strict_TSP'],'all_four_correct':w['all_four_correct'],'ratio':float(r[wi]),'strong_margin':float(margin[wi]),'user_end_ratio':float(ur[wi]),'user_end_strong_margin':float(um[wi])}
            p.update({k:v for k,v in original[wi].items() if k!='scenario_id'})
            for role,case_index in zip(ROLES,w['indices'],strict=True):
                p[role+'_coefficient']=float(a[case_index,0]);p[role+'_relative_contribution_norm']=float(norms[idx,case_index,0])
                for field in ('case_id','question','response','outcome','gold','lure'):p[role+'_'+field]=b[role+'_'+field]
            pairs.append(p)
    assert sha(path)==before
    dump(OUT/'candidate_results.json',{'selection_sha256':before,'candidates':results})
    flat=[]
    for r in results:
        record={k:v for k,v in r.items() if not isinstance(v,dict)}
        for key,value in r.items():
            if isinstance(value,dict):
                for name,obj in value.items():
                    if isinstance(obj,dict):record.update({key+'_'+name+'_'+k:v for k,v in obj.items()})
                    else:record[key+'_'+name]=obj
        flat.append(record)
    csv_write(OUT/'candidates.csv',flat);csv_write(OUT/'paired_activations_and_answers.csv',pairs)
    summary={'experiment_id':OUT.name,'models':[],'selected_rows':len(results),'unique_selected_namespaces':len({r['feature_namespace'] for r in results}),'heldout_direction_reproduced_unique_namespaces':len({r['feature_namespace'] for r in results if r['heldout_control_high_direction_reproduced']}),'independent_causal_confirmation':False,'SAE_checkpoints':320,'raw_model_layers':160,'input_prompts_per_model':700}
    for model in MODELS:
        group=[r for r in results if r['model_key']==model];held=[r for r in group if r['has_heldout_TSP']];rep=[r for r in held if r['heldout_control_high_direction_reproduced']]
        summary['models'].append({'model':model,'strict_TSP_worlds':sum(w['strict_TSP'] for w in worlds[model]),'selected_rows':len(group),'selected_unique_features':len({r['feature_namespace'] for r in group}),'heldout_evaluable_unique_features':len({r['feature_namespace'] for r in held}),'heldout_direction_reproduced_unique_features':len({r['feature_namespace'] for r in rep}),'reproduced_types':sorted({r['family'] for r in rep}),'case_level_only_unique_features':len({r['feature_namespace'] for r in group if not r['has_heldout_TSP']}),'heldout_enrichment_assessable_rows':sum(r['heldout_enrichment_assessable'] for r in group),'heldout_enrichment_reproduced_rows':sum(r['heldout_enrichment_reproduced'] for r in group)})
    dump(OUT/'summary.json',summary)
    dump(OUT/'validation.json',{'status':'PASS','all_source_SAE_artifact_hashes_verified':320,'discovery_readouts_recomputed':len(results),'selection_sha256_unchanged':before,'pair_rows':len(pairs),'no_steering':True})
    render(summary,results,pairs)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


def render(summary,results,pairs):
    esc=lambda x:html.escape(str(x))
    table=''.join(f'<tr><td>{m["model"]}</td><td>{m["strict_TSP_worlds"]}</td><td>{m["selected_unique_features"]}</td><td>{m["heldout_evaluable_unique_features"]}</td><td>{m["heldout_direction_reproduced_unique_features"]}</td><td>{esc(", ".join(LABELS[f] for f in m["reproduced_types"]))}</td></tr>' for m in summary['models'])
    cards=[]
    for feature in sorted(results,key=lambda r:(MODELS.index(r['model_key']),not r['heldout_control_high_direction_reproduced'],r['family'],r['top_k'],r['branch'],r['bank_rank'])):
        idx=feature['selection_index'];d=feature['discovery_TSP']['strong_margin'];h=feature['heldout_TSP']['strong_margin']
        label={'case_level_only':'사례 수준·검증용 TSP 없음','heldout_direction_reproduced':'별도 TSP에서 방향 재현','heldout_direction_not_reproduced':'별도 TSP에서 기준 미충족'}[feature['evidence_level']]
        details=[]
        for p in [p for p in pairs if p['selection_index']==idx and p['strict_TSP']]:
            rolecards=''.join(f'<div><b>{role} · 계수 {p[role+"_coefficient"]:.4g}</b><pre>{esc(p[role+"_question"])}</pre><p>답: {esc(p[role+"_response"])} ({esc(p[role+"_outcome"])})</p></div>' for role in ROLES)
            details.append(f'<details><summary>{esc(p["scenario_id"])} · {p["analysis_split"]} · r={p["ratio"]:.3f} · 강한 차이={p["strong_margin"]:.3f}</summary><div class="grid">{rolecards}</div></details>')
        cards.append(f'<article data-model="{feature["model_key"]}"><h3>{feature["model_key"]} · {esc(LABELS[feature["family"]])} · K{feature["top_k"]} · L{feature["layer"]} · feature {feature["feature_id"]}</h3><p><b>{label}</b> · {esc(feature["branch"])}</p><p class="namespace">{esc(feature["feature_namespace"])}</p><p>두 대조가 두 함정보다 모두 높은 상황: 발견 {d["positive"]}/{d["n"]}, 별도 확인 {h["positive"]}/{h["n"]}. 발견 평균 r={feature["discovery_mean_ratio"]:.3f}; FVU={feature["discovery_prompt_end_centered_FVU"]:.3f}.</p><p>작은 표본의 방향 확인이며 통계적·인과적 확증이 아니다. 같은 유형의 모두 정답 배경: 발견 {feature["discovery_both_correct"]["ratio"]["n"]}, 별도 확인 {feature["heldout_both_correct"]["ratio"]["n"]}.</p>'+''.join(details)+'</article>')
    page='<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>보강본 TSP SAE 후보</title><style>body{font:16px/1.6 system-ui;max-width:1240px;margin:36px auto;padding:0 18px;background:#f5f7fa;color:#18283d}table{border-collapse:collapse;width:100%;background:white}td,th{border:1px solid #cdd7e3;padding:9px;text-align:left}article{background:white;border:1px solid #d5deea;border-radius:10px;margin:20px 0;padding:18px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}pre{white-space:pre-wrap;font:14px/1.6 system-ui;background:#f1f4f8;padding:10px}.namespace{font-size:12px;overflow-wrap:anywhere;color:#596a80}summary{cursor:pointer;padding:8px}.notice{background:#fff1d4;padding:14px}@media(max-width:750px){.grid{grid-template-columns:1fr}}</style><h1>보강본의 실제 TSP에서 찾은 SAE 후보</h1><p>175상황 × 4표현 × 4모델의 전층을 새로 수집하고 320공식 SAE를 인코딩했다. 두 대조 모두 정답·두 함정 모두 지정 함정답인 엄격TSP만 주 검색 대상으로 사용했다.</p><p class="notice"><b>추론의 정답 feature로 확정하지 않는다.</b> TSP가1~4개인 유형은 사례 수준 탐색이다. 별도 확인이 가능한 유형도 평가용 TSP가3~4개로 적고, 기존9B 적응적 보강 데이터다. 통계적 유의성이나 새 문장 틀 일반화를 주장하지 않는다. Steering은 수행하지 않았다.</p><p>r은 두 대조 평균 계수와 두 함정 평균 계수의 차이를 합으로 나눈 값이다. 강한 차이는 대조의 최솟값과 함정의 최댓값의 차이를 합으로 나눈 값이다. 강한 차이가 양수이면 두 대조 모두 두 함정보다 높다. 같은 유형에서 모두 정답인 배경과의 차이도 조사했으나 충분한 배경이 없는 유형은 TSP 특이성을 판단하지 않는다.</p><table><thead><tr><th>모델</th><th>엄격TSP</th><th>고유 후보</th><th>별도 확인 가능 후보</th><th>방향 재현 후보</th><th>재현 유형</th></tr></thead><tbody>'+table+'</tbody></table><p>같은 모델·SAE revision·층·feature 좌표를 고유 후보로 센다. 서로 다른SAE의 같은 번호를 같은 개념으로 묶지 않는다. 층은0부터 센다.</p>'+''.join(cards)+'</html>'
    (OUT/'report.html').write_text(page,encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['discover','validate']);args=parser.parse_args()
    {'discover':discover,'validate':validate}[args.stage]()
