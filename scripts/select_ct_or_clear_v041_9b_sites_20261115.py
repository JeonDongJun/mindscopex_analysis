"""Training-only completed raw oracle site ordering for frozen SAE fitting."""
from pathlib import Path
import collections,hashlib,json,sys
R=Path(__file__).resolve().parents[1];O=R/'results/ct_or_clear_v041_9b_causal_20261115';V=O/'verified_remote/run'
read=lambda p:json.loads(p.read_text(encoding='utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
rule={'scope':'Completed training-only raw oracle grid; no validation/evaluation response or activation selects sites','prefill_expected':512,'continuation_expected':128,'per_family_sites':2,'different_layers_required_within_family':True,'site_ranking':['descending_actual_corrected_training_seed_count','descending_mean_fullanswer_gold_minus_lure_TF_margin','ascending_layer','lexical_group','lexical_mode'],'secondary_site_rule':'Take highest-ranked site whose layer differs from first site; maximum4 sites/4layers/2families.','diagnostic_policy':'First site per family, K100,16 finite-training-TF-ranked features, natural dose1; vector bytes and IDs frozen before validation.'}
dump(O/'raw_site_selection_rule.json',rule)
if '--freeze-rule-only' in sys.argv:print(json.dumps({'rule_sha256':sha(O/'raw_site_selection_rule.json')}));sys.exit(0)
raw=[json.loads(line) for line in (V/'raw/results.jsonl').read_text().splitlines()];decode=[json.loads(line) for line in (V/'raw/decode_results.jsonl').read_text().splitlines()]
assert len(raw)==512 and len(decode)==128
seedjob=read(O/'root_raw_release.json');seeds=seedjob['world_ids'];panels=collections.defaultdict(list)
for row in raw+decode:
    assert row['world_id'] in seeds and row['analysis_split']=='train'
    mode='continuation' if row.get('label')=='raw_C_minus_T_continuation' else 'prefill'
    group='prompt_end' if mode=='continuation' else row['anchor_group']
    panels[(row['family'],row['layer'],group,mode)].append(row)
ranked=collections.defaultdict(list)
for (family,layer,group,mode),rows in panels.items():
    assert len(rows)==2
    ranked[family].append({'family':family,'layer':layer,'group':group,'mode':mode,'actual_corrected_train_seed_count':sum(r['valid'] and r['grade']['outcome']=='correct' for r in rows),'mean_fullanswer_TF_margin':sum(r['teacher_forced']['margin'] for r in rows)/len(rows),'seed_worlds':[wid for wid in seeds if any(r['world_id']==wid for r in rows)]})
sites=[];rank_order={}
for family,rows in sorted(ranked.items()):
    rows.sort(key=lambda s:(-s['actual_corrected_train_seed_count'],-s['mean_fullanswer_TF_margin'],s['layer'],s['group'],s['mode']))
    rank_order[family]=rows;chosen=[];layers=set()
    for site in rows:
        if site['layer'] in layers:continue
        chosen.append(site);layers.add(site['layer'])
        if len(chosen)==2:break
    sites.extend(chosen)
job={'stage':'fit_sae','root_release':False,'audit_release':False,'baseline_sha256':seedjob['baseline_sha256'],'raw_SHA256':sha(V/'raw/results.jsonl'),'decode_SHA256':sha(V/'raw/decode_results.jsonl'),'sites':sites,'site_selection_rule_sha256':sha(O/'raw_site_selection_rule.json'),'actual_generation_diagnostics_required':True,'K':[50,100],'natural_feature_counts':[1,4,16,64],'natural_lambda':1,'maximum_primary_generation_diagnostics':128,'truncation_extensions_count_against_global4000':True,'maximum_finite_TF_forwards_estimate':2720,'all_SAE_checkpoint_encoders_primary_FP32':True,'additional_grammar_controls':'Only actual newly both-correct probes, train only; newly induced grammar TSP excluded from positive fitting.'}
dump(O/'raw_site_rank_order.json',rank_order);dump(O/'proposed_sae_fit_job.json',job)
print(json.dumps({'sites':sites,'job_sha256':sha(O/'proposed_sae_fit_job.json'),'rule_sha256':sha(O/'raw_site_selection_rule.json')}))
