"""Static descriptive plot, created only after all 720 frontier pairs arrive."""
import csv,sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import run_ct_or_clear_v03_frontier_20261115 as R
OUT=R.OUT/'report'
LABELS={'sum_difference':'Sum and difference','work_rate':'Work rate / parallelism','sequential_percentage':'Sequential percentage','denominator_switch':'Denominator switch','base_rate':'Base rate / inverse conditional','irrelevant_number':'Irrelevant number','state_tracking':'State tracking','reported_claim':'Reported claim / source','rule_violation_search':'Rule violation search','finite_set_scope':'Finite-set scope','category_binding':'Category binding','presupposition_entity_substitution':'Presupposition / entity substitution'}
def main():
    R.bind()
    summary=R.read(OUT/'analysis_summary.json');assert all(m['received_pairs']==720 for m in summary['combined_all720_models'])
    rows=list(csv.DictReader((OUT/'families_detailed.csv').open(encoding='utf-8-sig')));families=R.read(R.DATA)['families'];models=R.MODELS
    panels=[]
    for part in['new_discovery','new_template_holdout']:
        panel={(r['family'],r['model']):(int(r['strict_TSP']),int(r['pairs']))for r in rows if r['partition']==part};panels.append(panel)
    vmax=max([k/n*100 for p in panels for k,n in p.values()]+[1]);fig,axes=plt.subplots(1,2,figsize=(12.6,6.8),sharey=True)
    plt.rcParams.update({'font.family':'DejaVu Sans'})
    for ax,panel,title in zip(axes,panels,['Discovery: 480 worlds','Frozen context holdout: 240 worlds']):
        values=np.array([[panel[(f,m)][0]/panel[(f,m)][1]*100 for m in models]for f in families]);im=ax.imshow(values,cmap='Blues',vmin=0,vmax=vmax,aspect='auto')
        for y,f in enumerate(families):
            for x,m in enumerate(models):
                k,n=panel[(f,m)];ax.text(x,y,f'{k}/{n}',ha='center',va='center',fontsize=9,color='white'if values[y,x]>vmax*.5 else'#172b4d')
        ax.set_title(title,fontsize=12,pad=12);ax.set_xticks(range(4),['Haiku 5.5','Grok 4.3','Mistral\nMedium 3.5','GLM 5.2\n(FP8)'],fontsize=9);ax.set_yticks(range(12),[LABELS[f]for f in families],fontsize=9);ax.tick_params(length=0)
        for spine in ax.spines.values():spine.set_visible(False)
    fig.suptitle('CT-OR Clear v0.3: Trap-Sensitive Pairs by type and model',fontsize=14,y=.985)
    fig.subplots_adjust(left=.29,right=.9,top=.9,bottom=.14,wspace=.08);bar=fig.colorbar(im,cax=fig.add_axes([.92,.2,.015,.6]));bar.set_label('TSP / evaluated worlds (%)',fontsize=9)
    fig.text(.29,.035,'Cells: exact TSP / received C-T pairs. First observations only; no IID or common-mechanism claim.',fontsize=8)
    for ext in['png','svg']:fig.savefig(OUT/('CT_OR_Clear_v03_TSP_types.'+ext),dpi=200)
    rows=R.E.rows();caseids={r['case_id']for r in rows};worldids={r['world_id']for r in rows};data=R.read(R.DATA)
    exposure={'dataset_sha256':R.SHA,'bank_worlds':720,'bank_question_forms':5760,'queried_worlds':len(worldids),'queried_unique_question_forms':len(caseids),'unqueried_forms_sharing_seen_worlds':5760-len(caseids),'data_API_responses':len(rows),'initial_discovery_C_T':3840,'holdout_C_T':1920,'selected_discovery_followup':132,'holdout_followup':0,'unqueried_v1_v2_forms':sum(c['variant']in[1,2]and c['case_id']not in caseids for c in data['cases']),'unqueried_CF_P_forms':sum(c['role']in['counterfactual','paraphrase']and c['case_id']not in caseids for c in data['cases']),'notes':['Bank api_exposure describes never queried AT CREATION; this per-run manifest describes the completed campaign.','Unqueried forms share seen worlds and are not fresh world holdouts.','Context groups separated; abstract grammar shared across partitions.']}
    R.V.write_json(OUT/'exposure_manifest.json',exposure)
    fig,ax=plt.subplots(figsize=(12,5.6));ax.set_axis_off();ax.set_xlim(0,1);ax.set_ylim(0,1)
    def box(x,y,text,color='#e8f1fa'):ax.text(x,y,text,ha='center',va='center',fontsize=11,bbox={'boxstyle':'round,pad=.7','facecolor':color,'edgecolor':'#496b8a'})
    def arrow(a,b):ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'->','color':'#496b8a','lw':1.6})
    box(.5,.89,'CT-OR Clear v0.3: 720 new worlds\n12 types × 60 worlds; 5,760 authored forms')
    box(.25,.62,'Discovery: 480 worlds\n4 context groups/type; 40 worlds/type');box(.75,.62,'Frozen context holdout: 240 worlds\n2 context groups/type; 20 worlds/type')
    arrow((.43,.80),(.28,.71));arrow((.57,.80),(.72,.71))
    box(.25,.35,'Initial C/T × 4 models: 3,840 responses\nSelected repeats + CF/P: 132 responses');box(.75,.35,'C/T × 4 models: 1,920 responses\nNo adaptive followups')
    arrow((.25,.53),(.25,.44));arrow((.75,.53),(.75,.44))
    box(.5,.10,f"{len(caseids):,} unique forms queried across all 720 worlds; {5760-len(caseids):,} forms unqueried\nUnqueried forms share seen worlds and are not a fresh world holdout",'#f4f6f8')
    fig.suptitle('Source and API exposure of the completed frontier campaign',fontsize=14,y=.99);fig.text(.03,.02,'Context groups are split, but abstract grammar is shared. Source SHA256: '+R.SHA[:16]+'…',fontsize=8)
    fig.tight_layout(rect=[0,.035,1,.97])
    for ext in['png','svg']:fig.savefig(OUT/('CT_OR_Clear_v03_source_exposure.'+ext),dpi=200)
    print(str(OUT/'CT_OR_Clear_v03_TSP_types.png'))
if __name__=='__main__':main()
