"""Read-only all96 comparison of provider-published MXFP4 and BF16 routes."""
from __future__ import annotations
import collections,csv,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import run_ct_or_clear_multivendor_20261115 as R
from scripts.openrouter_common import read_jsonl
MODEL='moonshotai/kimi-k3.1-pro';BF=ROOT/'results/ct_or_clear_kimi_bf16_20261115'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def main():
    primary=read(R.OUT/'report/summary.json');bf=read(BF/'summary.json');plan=read(BF/'run_plan.json')
    assert R.sha(Path(ROOT/'scripts/run_ct_or_clear_kimi_bf16_20261115.py'))==plan['wrapper_sha256']
    assert R.sha(R.DATA)==plan['dataset_sha256']==primary['dataset_sha256']
    old=next(x for x in primary['models']if x['model']==MODEL);acceptable={'correct','lure','other_incorrect'}
    with (R.OUT/'report/paired.csv').open(encoding='utf-8-sig',newline='')as f:
        pp={p['world_id']:p for p in csv.DictReader(f)if p['model']==MODEL and p['variant']=='0'and p['replicate']=='0'}
    rows=read_jsonl(BF/'stage_initial/responses.jsonl')
    def off(r):
        e=r.get('off_evidence')or{}
        return r['status']=='ok'and e.get('reasoning_tokens')==0 and not e.get('trace_fields')and not e.get('visible_thinking_tags')
    assert len(pp)==len(bf['pairs'])==96 and len(rows)==192 and all(off(r)for r in rows)
    comparisons=[]
    for p in bf['pairs']:
        o=pp[p['world_id']]
        comparisons.append({'world_id':p['world_id'],'family':p['family'],
            **{'MXFP4_'+k:o[k]for k in ['control_exact','trap_exact','control_semantic','trap_semantic']},
            **{'BF16_'+k:p[k]for k in ['control_exact','trap_exact','control_semantic','trap_semantic']},
            'MXFP4_strict_TSP':o['strict_TSP']=='True','MXFP4_semantic_TSP':o['semantic_TSP']=='True',
            'BF16_strict_TSP':p['strict_TSP'],'BF16_semantic_TSP':p['semantic_TSP']})
    out={'model':MODEL,'date':'2026-11-15','same_original_worlds':96,'inputs_per_route':192,
        'main_route':'decart/mxfp4','sensitivity_route':'deepinfra/bf16','BF16_all192_OFF_verified':True,
        'MXFP4':{'strict_control_correct':old['exact_control_correct'],'strict_trap_correct':old['exact_trap_correct'],
            'strict_trap_lure':old['exact_trap_lure'],'strict_TSP':old['exact_TSP'],'strict_usable_pairs':old['exact_usable_answer_pairs'],
            'semantic_control_correct':old['semantic_control_correct'],'semantic_trap_correct':old['semantic_trap_correct'],
            'semantic_trap_lure':old['semantic_trap_lure'],'semantic_TSP':old['semantic_TSP'],'semantic_usable_pairs':old['semantic_usable_answer_pairs']},
        'BF16':{k:bf[k]for k in ['strict_control_correct','strict_trap_correct','strict_TSP','semantic_control_correct','semantic_trap_correct','semantic_TSP']},
        'old_semantic_TSP_worlds_on_BF16':[p for p in comparisons if p['MXFP4_semantic_TSP']],
        'GLM_BF16':'No published BF16 endpoint in saved metadata; no BF16-labelled GLM experiment performed.',
        'limits':['Published precision metadata only; no independent weight byte verification.',
            'Provider, serving implementation, chat-template handling and sampling also differ, so this is not an isolated causal quantization experiment.',
            'No TSP in one BF16 run does not establish zero risk or a stable model-intrinsic distinction.',
            'MXFP4 base_rate_08 visibly misread 62/3 percent as 20/3 percent. A digit/fraction misreading is an alternative mechanism to inverse-conditional shortcut. Its observed C-correct/T-lure grade is unchanged.',
            'Frozen primary exact grader and the separately frozen generic formatting/rounding audit stay separate.'],
        'worlds':comparisons}
    for tier in ['strict','semantic']:
        k='exact'if tier=='strict'else'semantic'
        out['BF16'][tier+'_usable_pairs']=sum(p['control_'+k]in acceptable and p['trap_'+k]in acceptable for p in bf['pairs'])
        out['BF16'][tier+'_trap_lure']=sum(p['trap_'+k]=='lure'for p in bf['pairs'])
    R.V.write_json(BF/'route_comparison.json',out)
    with(BF/'route_comparison.csv').open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,comparisons[0]);w.writeheader();w.writerows(comparisons)
    print(json.dumps({k:v for k,v in out.items()if k not in ['worlds','old_semantic_TSP_worlds_on_BF16']},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
