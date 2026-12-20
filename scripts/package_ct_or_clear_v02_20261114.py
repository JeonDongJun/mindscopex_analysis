"""Static scientific figure and credential-free reproducibility archive."""
from __future__ import annotations
import hashlib,json,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.run_ct_or_clear_v02_20261114 import write_json
OUT=ROOT/'results/ct_or_clear_v02_20261114';REPORT=OUT/'report'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data=json.loads((REPORT/'summary.json').read_text());fam=data['families'];names={'sum_difference':'Sum and difference','work_rate':'Parallel work rates','sequential_percentage':'Sequential percentages','denominator_switch':'Changed denominator','base_rate':'Inverse conditional / base rate','irrelevant_number':'Irrelevant quantity','state_tracking':'State updates','reported_claim':'Source binding','rule_violation_search':'Conditional-rule violations','finite_set_scope':'Finite-set scope','category_binding':'Given facts vs category prior','presupposition_entity_substitution':'Entity / event substitution'}
    fig,ax=plt.subplots(figsize=(11,7.5));ys=list(range(len(fam)));ax.barh([y+.17 for y in ys],[f['any_lure_worlds'] for f in fam],height=.32,color='#aeb8c4',label='Designated lure observed');ax.barh([y-.17 for y in ys],[f['TSP_worlds'] for f in fam],height=.32,color='#285ca8',label='Lure + matched control correct (TSP)');ax.set_yticks(ys,[names[f['family']] for f in fam]);ax.invert_yaxis();ax.set_xlim(0,8.8);ax.set_xticks(range(9));ax.set_xlabel('Unique development worlds (8 tested per family)');ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    for y,f in zip(ys,fam):
        ax.text(f['any_lure_worlds']+.08,y+.17,str(f['any_lure_worlds']),va='center',fontsize=9,color='#596572');ax.text(f['TSP_worlds']+.08,y-.17,str(f['TSP_worlds']),va='center',fontsize=9,color='#285ca8')
    ax.legend(loc='lower right',frameon=False,fontsize=9);fig.suptitle('CT-OR Clear v0.2.0-dev: observed OFF-model shortcuts',fontsize=15,y=.98);fig.text(.5,.925,'96 development worlds; three search models; up to three prespecified wordings',ha='center',fontsize=10);fig.text(.5,.025,'48 template worlds remain unqueried. Adaptive selected observations are not population failure rates.',ha='center',fontsize=9);fig.subplots_adjust(left=.32,right=.97,top=.88,bottom=.11);fig.savefig(REPORT/'CT_OR_Clear_observations.png',dpi=180);plt.close(fig)
    files=[]
    for folder in [ROOT/'experiments/assets/ct_or_clear_v02_20261114',OUT,ROOT/'experiments/assets/ct_or_clear_20261114',ROOT/'results/ct_or_clear_20261114',ROOT/'results/ct_or_clear_v01_protocol2_20261114']:
        for p in folder.rglob('*'):
            if p.is_file() and p.suffix in ['.json','.jsonl','.csv','.png','.md'] and p.name not in ['delivery_manifest.json'] and not p.name.endswith('.tmp'):files.append(p)
    for name in ['scripts/build_ct_or_clear_v02_20261114.py','scripts/audit_ct_or_clear_v02_20261114.py','scripts/review_ct_or_clear_final_20261114.py','scripts/run_ct_or_clear_v02_20261114.py','scripts/ct_or_clear_v02_engine_20261114.py','scripts/run_ct_or_clear_20261114.py','scripts/build_ct_or_clear_20261114.py','scripts/ct_or_clear_preflight_20261114.py','scripts/report_ct_or_clear_v02_20261114.py','scripts/audit_ct_or_clear_rounding_20261114.py','scripts/verify_ct_or_clear_delivery_20261114.py','scripts/package_ct_or_clear_v02_20261114.py','scripts/openrouter_common.py','tests/test_ct_or_clear_final_parser_20261114.py','tests/test_ct_or_clear_rounding_20261114.py','docs/ct_or_clear_frontier_methods_20261114.md','docs/ct_or_clear_20261114_literature.md','docs/ct_or_clear_research_protocol_20261114.md']:
        p=ROOT/name
        if p.exists():files.append(p)
    files=sorted(set(files));bundle=REPORT/'CT_OR_Clear_v0.2.0_dev_20261114.zip'
    with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:z.write(p,p.relative_to(ROOT).as_posix())
    receipt={'bundle':str(bundle.relative_to(ROOT)),'bytes':bundle.stat().st_size,'sha256':sha(bundle),'contents':{p.relative_to(ROOT).as_posix():{'bytes':p.stat().st_size,'sha256':sha(p)} for p in files},'credentials_excluded':'Onlyexplicitwhitelistedfiles;no.env/authheaders/keys/weightsincluded.'};write_json(REPORT/'delivery_manifest.json',receipt);print(json.dumps({k:receipt[k] for k in ['bundle','bytes','sha256']}))
if __name__=='__main__':main()
