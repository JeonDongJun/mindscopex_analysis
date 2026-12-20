from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];O=R/'results/ct_or_clear_v03_qwen_sae_20261115/strict';X=O/'recovered/exploratory_scarce_TSP_27b';F=O/'figures';F.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def rows(p):return[json.loads(x)for x in p.read_text(encoding='utf-8').splitlines()if x.strip()]
def save(fig,name):
    fig.savefig(F/(name+'.png'),dpi=180,bbox_inches='tight');fig.savefig(F/(name+'.svg'),bbox_inches='tight');plt.close(fig)
def main():
    summary=read(O/'native_summary.json');screen=rows(X/'all64_raw_screen.jsonl');families=['rule_violation_search','state_tracking'];colors=['#255f85','#9c4728']
    fig,axes=plt.subplots(2,1,figsize=(9,5.8),sharex=True)
    for ax,family,color in zip(axes,families,colors):
        rr=sorted([r for r in screen if r['family']==family],key=lambda r:r['layer']);chosen=max([r for r in rr if r['layer']!=63],key=lambda r:(r['margin_gain'],-r['layer']))
        ax.plot([r['layer']for r in rr],[r['margin_gain']for r in rr],color=color,lw=1.5);ax.axhline(0,color='grey',lw=.7);ax.axvline(chosen['layer'],ls='--',color=color,lw=1);ax.scatter([63],[rr[-1]['margin_gain']],marker='x',color='black',s=35,label='Final block: common-prefix negative control')
        ax.set_title(f'{family}: one fitting pair; selected layer {chosen["layer"]}',fontsize=10,loc='left');ax.set_ylabel('Gold–lure logP gain');ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.18)
    axes[-1].set_xlabel('Post-block layer (zero-based)');axes[-1].set_xlim(0,63);axes[0].legend(fontsize=7,loc='upper right');fig.suptitle('All-layer raw-direction screen: exploratory training-case proxy',fontsize=12);fig.tight_layout();save(fig,'posthoc_raw_all64_screen')
    configs=summary['posthoc_case_study']['configs'];fig,ax=plt.subplots(figsize=(7,4.5));seen=set()
    for c in configs:
        key=(c['family'],c['K'])
        if key in seen:continue
        seen.add(key);color=colors[families.index(c['family'])];ax.scatter(c['FVU'],c['contrast_cosine'],s=70,marker='o'if c['K']==50 else's',color=color,label=f'{c["family"]}, K{c["K"]}, L{c["layer"]}')
    ax.axvline(1,color='grey',ls='--',lw=1,label='FVU=1: cohort-mean baseline');ax.set_xlim(0,9);ax.set_ylim(0,1);ax.set_xlabel('State reconstruction FVU on small case-study cohort');ax.set_ylabel('Cosine: decoded vs raw fitting C−T contrast');ax.set_title('Four official SAE checkpoints; no natural steering repair observed');ax.legend(fontsize=7,loc='upper right');ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.15);fig.tight_layout();save(fig,'posthoc_SAE_quality')
    fig,axes=plt.subplots(2,1,figsize=(11,5.5));diagnostics=rows(X/'BF16_reencoding.jsonl')
    for ax,family in zip(axes,families):
        c=next(c for c in configs if c['family']==family and c['K']==100 and c['features']==16);d=next(r for r in diagnostics if r['config_id']==c['id']);features=d['target_deltas'];before=np.asarray([r['before']for r in features]);after=np.asarray([r['after']for r in features]);control=before+np.asarray(c['natural_weights']);values=np.stack([control,before,after]);im=ax.imshow(values,aspect='auto',cmap='viridis',vmin=0);ax.set_yticks([0,1,2],['Control: original','Trap: original','Trap+direction: arithmetic']);ax.set_xticks(range(len(features)),[str(r['feature_id'])for r in features],rotation=40,ha='right',fontsize=7);ax.set_title(f'{family}, K100 L{c["layer"]}: stored fitting-state re-encoding, not runtime capture',loc='left',fontsize=10);fig.colorbar(im,ax=ax,pad=.01,label='Sparse coefficient')
    fig.suptitle('Dictionary coordinates change without a correct trap answer',fontsize=12);fig.tight_layout();save(fig,'posthoc_target_coefficients')
    print(json.dumps({'figures':[str(p.relative_to(R))for p in F.iterdir()]}))
if __name__=='__main__':main()
